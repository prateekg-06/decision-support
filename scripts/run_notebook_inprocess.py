"""
In-process execution of notebooks/analysis.ipynb.
Avoids ZeroMQ / TCP socket restrictions on Windows by executing directly
via IPython's InteractiveShell, capturing stdout, results, and matplotlib plots.
"""
import os
import sys
from pathlib import Path

# MUST set environment variables before importing matplotlib or IPython
WORKSPACE = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = WORKSPACE / "notebooks"

tmp_ip = WORKSPACE / ".tmp_ipython"
tmp_mpl = WORKSPACE / ".tmp_mpl"
tmp_ip.mkdir(parents=True, exist_ok=True)
tmp_mpl.mkdir(parents=True, exist_ok=True)

os.environ["IPYTHONDIR"] = str(tmp_ip)
os.environ["MPLCONFIGDIR"] = str(tmp_mpl)
os.environ["MPLBACKEND"] = "Agg"

os.chdir(NOTEBOOKS_DIR)
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

import base64
import io
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.core.interactiveshell import InteractiveShell

def run_notebook():
    shell = InteractiveShell.instance()
    nb_path = NOTEBOOKS_DIR / "analysis.ipynb"
    print(f"Loading {nb_path}...")
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    exec_count = 1
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue

        code = "".join(cell["source"])
        print(f"Executing code cell {idx}...")
        
        stdout_buf = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = stdout_buf
        
        try:
            result = shell.run_cell(code)
        finally:
            sys.stdout = old_stdout

        outputs = []
        text_out = stdout_buf.getvalue()
        if text_out:
            lines = [line + "\n" for line in text_out.splitlines()]
            outputs.append({
                "name": "stdout",
                "output_type": "stream",
                "text": lines
            })

        if result.error_before_exec is not None:
            print(f"Error before exec in cell {idx}: {result.error_before_exec}")
            raise result.error_before_exec

        if result.error_in_exec is not None:
            print(f"Error in cell {idx}: {result.error_in_exec}")
            raise result.error_in_exec

        if result.result is not None:
            outputs.append({
                "data": {
                    "text/plain": [repr(result.result)]
                },
                "execution_count": exec_count,
                "metadata": {},
                "output_type": "execute_result"
            })

        # Capture any rendered matplotlib figures
        fig_nums = plt.get_fignums()
        if fig_nums:
            for fnum in fig_nums:
                fig = plt.figure(fnum)
                img_buf = io.BytesIO()
                fig.savefig(img_buf, format="png", bbox_inches="tight")
                img_buf.seek(0)
                img_b64 = base64.b64encode(img_buf.read()).decode("utf-8")
                outputs.append({
                    "data": {
                        "image/png": img_b64,
                        "text/plain": [f"<Figure size {fig.get_size_inches()[0]}x{fig.get_size_inches()[1]} with {len(fig.axes)} Axes>"]
                    },
                    "metadata": {},
                    "output_type": "display_data"
                })
            plt.close("all")

        cell["outputs"] = outputs
        cell["execution_count"] = exec_count
        exec_count += 1

    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    print(f"Successfully evaluated all code cells in {nb_path}!")

if __name__ == "__main__":
    run_notebook()
