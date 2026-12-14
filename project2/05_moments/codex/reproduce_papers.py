"""Reproduce the submitted PRD and PRL tables using the original analysis notebooks."""

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
PAPER_REVISION = "f6380f99bcd2a7b26952f12274e1a641a7a95eb0"
PLOT_NOTEBOOK = "plot_paper_a2dep_bar.ipynb"
VARIANTS = ("step1", "case3", "step2", "case6", "case7")
RESULT_TABLES = ("A20_re", "B20_re", "J_re", "L_re")
NUMBER = re.compile(r"(?<![.\w])[+-]?(?:\d+\.\d+|\d+)(?:\(\d+(?:\.\d+)?\))+")


def historical_source(filename):
    path = f"project2/05_moments/{filename}"
    return subprocess.check_output(["git", "show", f"{PAPER_REVISION}:{path}"], cwd=PROJECT)


def historical_notebook(filename):
    return json.loads(historical_source(filename))


def execute_cells(notebook, indices, namespace, name):
    for index in indices:
        cell = notebook["cells"][index]
        if cell["cell_type"] != "code":
            continue
        source = "".join(
            line for line in cell["source"] if not line.lstrip().startswith("%")
        )
        exec(compile(source, f"{name}:cell{index}", "exec"), namespace)


def route_outputs(yu, output, source_stage):
    paths = {
        "path_fig_internal": ("fig", "internal_ignore"),
        "path_fig": ("fig", "reg_ignore"),
        "path_pkl_internal": ("pkl", "internal_ignore"),
        "path_pkl": ("pkl", "reg_ignore"),
    }

    def setpath(label):
        for attribute, (category, directory) in paths.items():
            path = output / category / label / directory
            path.mkdir(parents=True, exist_ok=True)
            setattr(yu, attribute, f"{path}/")

    def load_pkl_reg(label, pathlabel=None):
        refitting = source_stage == "plateaus" and pathlabel is None
        if pathlabel is None:
            candidate = Path(yu.path_pkl)
            pathlabel = candidate.parent.name
        else:
            candidate = output / "pkl" / pathlabel / "reg_ignore"
        label = yu.any2filename(label)
        if refitting and pathlabel == "analysis_xJ_syst":
            # Force the original notebook to refit the intercepts from its saved plateau samples.
            if label.rsplit("/", 1)[-1].startswith("ttej_key2bare_"):
                return None
        archive = PROJECT / "pkl" / pathlabel / "reg_ignore"
        for directory in (candidate, archive):
            result = yu.load_pkl(directory / f"{label}.pkl")
            if result is not None:
                return result
        return None

    finalize = yu.finalizePlot

    def finalize_plot(file=None, closeQ=None, mkdirQ=False, tightQ=True):
        if source_stage == "plateaus" and isinstance(file, str) and "/Q2fit_" in file:
            # The original fit code draws a diagnostic per cut and channel.
            return finalize(closeQ=True, tightQ=False)
        return finalize(file, closeQ=closeQ, mkdirQ=mkdirQ or file is not None, tightQ=tightQ)

    yu.setpath = setpath
    yu.load_pkl_reg = load_pkl_reg
    yu.finalizePlot = finalize_plot


def rerun_analysis(yu, output, source_stage):
    if source_stage == "paper-samples":
        return
    for variant in VARIANTS:
        name = f"analysis_xJ_syst_{variant}.ipynb"
        source = historical_source(name)
        print(f"Rerunning {name} (sha256 {hashlib.sha256(source).hexdigest()})", flush=True)
        notebook = json.loads(source)
        namespace = {"__name__": "__main__"}
        for path in ("fig/analysis_xJ_syst/internal_ignore", "pkl/analysis_xJ_syst/reg_ignore"):
            # The notebooks expect these subdirectories to exist when plotting or saving.
            (output / path / variant).mkdir(parents=True, exist_ok=True)
        with (output / f"{variant}.log").open("w") as log, redirect_stdout(log):
            for index in range(13):
                if source_stage == "plateaus" and index in (4, 7):
                    observable = "A20" if index == 4 else "B20"
                    # The final results use these windows. The remaining windows were exploratory.
                    namespace["tftcphys"] = list(dict.fromkeys([
                        namespace[f"tftcphy_{observable}_conn"],
                        namespace[f"tftcphy_{observable}_discq"],
                        *namespace[f"nst2tftcphy_{observable}_discg"].values(),
                    ]))
                execute_cells(notebook, (index,), namespace, name)
        base = f"pkl/analysis_xJ_syst/reg_ignore/{variant}"
        for observable in ("A20", "B20", "J"):
            filename = f"{base}/key2phy_{observable}.pkl"
            original = yu.load_pkl(PROJECT / filename)
            regenerated = yu.load_pkl(output / filename)
            keys = [key for key in original if key[0] in ("b", "c", "d", "e", "a=#_final")]
            mismatches = [
                key for key in keys if key not in regenerated or not yu.np.allclose(
                    original[key], regenerated[key], rtol=1e-7, atol=1e-10, equal_nan=True
                )
            ]
            print(f"{variant} {observable}: {len(keys) - len(mismatches)}/{len(keys)} sample arrays match")
            if mismatches:
                print(f"{variant} {observable}: mismatched keys {mismatches}", flush=True)


def paper_tables(output):
    notebook = historical_notebook(PLOT_NOTEBOOK)
    namespace = {"__name__": "__main__"}
    execute_cells(notebook, (0, 2, 15, 16, 17), namespace, PLOT_NOTEBOOK)
    generated = {}
    for table, quantity, ratios, size in (
        ("A20_re", "A20", [1.15, 1.0], (5.6, 7.4)),
        ("B20_re", "B20", [1, 1, 2], (5.6, 7.4)),
        ("J_re", "J", [1.15, 1.0], (5.6, 7.4)),
        ("L_re", "L", [1], (5.6, 3.7)),
    ):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            namespace["run"](namespace[f"key2phy_{quantity}s"], quantity, ratios, size)
        generated[table] = buffer.getvalue()
    execute_cells(notebook, (3, 5, 6, 7, 9, 10, 11, 12, 13, 19, 23, 24), namespace, PLOT_NOTEBOOK)
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        execute_cells(notebook, (21,), namespace, PLOT_NOTEBOOK)
    generated["val"] = buffer.getvalue()
    for table, result in generated.items():
        (output / f"{table}.tex").write_text(result)
    return generated


def numeric_rows(lines):
    rows = []
    for line in lines:
        if "&" not in line:
            continue
        numbers = NUMBER.findall(line)
        if numbers:
            rows.append(numbers)
    return rows


def mass_table(yu, output):
    name = "plot_paper_c2pt.ipynb"
    notebook = historical_notebook(name)
    namespace = {"__name__": "__main__"}
    execute_cells(notebook, (0,), namespace, name)
    # The backup contains the E112 two-point fits used in the submitted table.
    selected = yu.load_pkl_reg("ens2pars_jk_meffnst_selected", pathlabel="analysis_c2pt_backup")
    for states, fits in enumerate(selected, start=1):
        namespace[f"ens2pars_jk_meff{states}st"] = fits
    namespace["ens2Njk"] = {ens: len(samples) for ens, samples in selected[0].items()}
    (Path(yu.path_fig_internal) / "c2pt").mkdir(exist_ok=True)
    with (output / "mN.log").open("w") as log, redirect_stdout(log):
        execute_cells(notebook, (5,), namespace, name)
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        execute_cells(notebook, (6,), namespace, name)
    result = buffer.getvalue()
    (output / "mN.tex").write_text(result)
    return result


def renormalization_table(yu, expected, output):
    source = PROJECT / "data_aux" / "RCs" / "raw"
    name = "processRenorms.ipynb"
    namespace = {"__name__": "__main__"}
    execute_cells(historical_notebook(name), (3,), namespace, name)
    nonsinglet = namespace["txt_to_dict"](source / "Zfactors_nonsinglet_MSbar2GeV.dat")
    rcs = yu.load_pkl(PROJECT / "data_aux" / "RCs_np_totalError.pkl")
    keys = ("ZvDd", "ZvDnd", "Zqq^s^10(mu!=nu)", "Zqg^10(mu!=nu)",
            "Zgq^10(mu!=nu)", "Zgg^10(mu!=nu)")
    rows = []
    with (output / "Zfactors.tsv").open("w") as report:
        print("key\tensemble\tmean\ttable_error\tanalysis_input_error", file=report)
        for key, expected_row in zip(keys, expected):
            row = []
            for ens, reference in zip("bcde", expected_row):
                if key in nonsinglet:
                    value = nonsinglet[key][ens.upper()]
                    mean = value["value"]
                    error = yu.np.hypot(value["stat_error"], value["syst_AIC"])
                    input_error = value["stat_error"]
                else:
                    mean, error = rcs[ens][key], rcs[ens][key + "_err"]
                    input_error = error
                precision = len(reference.split("(")[0].partition(".")[2])
                row.append(f"{mean:.{precision}f}({round(error * 10**precision)})")
                print(key, ens, mean, error, input_error, sep="\t", file=report)
            rows.append(row)
    return rows


def compare_tables(yu, manifest, generated, output):
    differences = []
    for table in (*RESULT_TABLES, "val", "mN", "Zfactors"):
        expected = numeric_rows(manifest[table])
        if table == "Zfactors":
            actual = renormalization_table(yu, expected, output)
        else:
            actual = numeric_rows(generated[table].splitlines())
        if [len(row) for row in expected] != [len(row) for row in actual]:
            raise ValueError(f"{table}: unexpected table shape {list(map(len, actual))}")
        n = sum(map(len, expected))
        before = len(differences)
        for i, (left, right) in enumerate(zip(expected, actual), start=1):
            for j, (wanted, got) in enumerate(zip(left, right), start=1):
                if wanted != got:
                    differences.append(f"{table} row {i} value {j}: {wanted} vs {got}")
        print(f"{table}: {n - (len(differences)-before)}/{n} printed entries match")
    return differences


def compare_archived_figures(manifest, output):
    # File names changed when moving some PDFs from the analysis tree into the manuscripts.
    wanted = set(manifest["long_figures"].values()) | set(manifest["short_figures"].values())
    matches = {}
    for path in sorted((PROJECT / "fig").rglob("*.pdf")):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in wanted:
            matches.setdefault(digest, []).append(str(path.relative_to(PROJECT)))
    inventory = {}
    for paper in ("long", "short"):
        expected = manifest[f"{paper}_figures"]
        inventory[paper] = {name: matches.get(digest, []) for name, digest in expected.items()}
        print(f"{paper} archived figures: {sum(bool(p) for p in inventory[paper].values())}/{len(expected)} exact files")
    (output / "archived_figures.json").write_text(json.dumps(inventory, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="source_stage", choices=("paper-samples", "intercepts", "plateaus"),
                        default="intercepts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-archived-figures", action="store_true")
    parser.add_argument("--q2-figures", action="store_true", help="regenerate the momentum-transfer figures")
    args = parser.parse_args()
    output = args.output.resolve()
    output.relative_to(HERE / "_ignore")
    output.mkdir(parents=True, exist_ok=False)
    os.chdir(PROJECT)
    source = output / "source"
    source.mkdir()
    for name in ("util.py", "util_moments.py"):
        (source / name).write_bytes(historical_source(name))
    sys.path[:0] = [str(source), str(PROJECT)]
    import util as yu

    yu.np.random.seed(1234)
    route_outputs(yu, output, args.source_stage)
    manifest = json.loads((HERE / "paper_v1_reference.json").read_text())
    rerun_analysis(yu, output, args.source_stage)
    generated = paper_tables(output)
    generated["mN"] = mass_table(yu, output)
    differences = compare_tables(yu, manifest, generated, output)
    if args.q2_figures:
        with (output / "Q2_figures.log").open("w") as log, redirect_stdout(log):
            for name, cells in (
                ("plot_paper_Q2dep.ipynb", range(12)),
                ("plot_paper_tinsdep.ipynb", (0, 1)),
            ):
                execute_cells(historical_notebook(name), cells, {"__name__": "__main__"}, name)
    (output / "table_differences.txt").write_text("\n".join(differences) + ("\n" if differences else ""))
    for difference in differences:
        print(difference)
    if args.check_archived_figures:
        compare_archived_figures(manifest, output)
    print(f"Results: {output}", flush=True)
    return bool(differences)


if __name__ == "__main__":
    sys.exit(main())
