"""
Executes notebooks/analysis.ipynb and saves output cells.
Sets JUPYTER and IPYTHON directories to workspace paths to avoid sandbox permission errors.
"""
import os
import sys
from pathlib import Path

# Set directories inside workspace so it runs cleanly in sandboxed environments
WORKSPACE = Path(__file__).resolve().parent.parent
os.environ["IPYTHONDIR"] = str(WORKSPACE / ".tmp_ipython")
os.environ["JUPYTER_CONFIG_DIR"] = str(WORKSPACE / ".tmp_jupyter")
os.environ["JUPYTER_DATA_DIR"] = str(WORKSPACE / ".tmp_jupyter_data")
os.environ["JUPYTER_RUNTIME_DIR"] = str(WORKSPACE / ".tmp_jupyter_runtime")
os.environ["MPLBACKEND"] = "Agg"

# Create directories
for d in [WORKSPACE / ".tmp_ipython", WORKSPACE / ".tmp_jupyter", WORKSPACE / ".tmp_jupyter_data", WORKSPACE / ".tmp_jupyter_runtime"]:
    d.mkdir(parents=True, exist_ok=True)

import nbformat
from nbclient import NotebookClient

def execute_notebook():
    nb_path = WORKSPACE / "notebooks" / "analysis.ipynb"
    print(f"Reading {nb_path}...")
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    print("Executing notebook cells with NotebookClient...")
    # resources cwd ensures imports from ".." work as expected
    client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(WORKSPACE / "notebooks")}})
    client.execute()

    print(f"Saving executed notebook with outputs to {nb_path}...")
    with open(nb_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    print("Execution complete! All cells evaluated and figures saved.")

if __name__ == "__main__":
    execute_notebook()
