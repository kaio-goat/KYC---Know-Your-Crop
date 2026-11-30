from pathlib import Path
import asyncio
import os
import sys
import nbformat
from nbclient import NotebookClient
from kyc_core import ROOT, initialize_directories

async def main():
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        raise SystemExit("Use the project .venv interpreter.")
    initialize_directories()
    runtime = ROOT / ".venv" / "jupyter-runtime"
    runtime.mkdir(exist_ok=True)
    os.environ["JUPYTER_RUNTIME_DIR"] = str(runtime)
    os.environ["IPYTHONDIR"] = str(ROOT / ".venv" / "ipython")
    for index, name in enumerate(("data_preprocessing","eda","training_data","model_training","explainability","robustness"), 1):
        path = ROOT / "notebooks" / f"{index:02}_{name}.ipynb"
        print(f"[{index}/6] Executing {path.name}", flush=True)
        notebook = nbformat.read(path, as_version=4)
        await NotebookClient(notebook, timeout=900, kernel_name="kyc-garden", resources={"metadata":{"path":str(ROOT)}}).async_execute(transport_encryption="required")
        nbformat.write(notebook, path)
        print(f"Completed {path.name}", flush=True)

if __name__ == "__main__":
    asyncio.run(main(), loop_factory=asyncio.SelectorEventLoop if os.name == "nt" else None)
