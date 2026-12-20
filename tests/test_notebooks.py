"""Les notebooks du dossier ``notebooks/`` s'exécutent sans erreur.

Chaque notebook est lu puis exécuté de bout en bout dans un noyau Jupyter ;
le fichier n'est pas modifié. Le test demande ``nbclient``, ``nbformat``,
``ipykernel`` et ``ipython`` (voir ``requirements-dev.txt``).
"""

from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")
pytest.importorskip("ipykernel")
pytest.importorskip("IPython")

# Avertissement inoffensif de pyzmq sous Windows (boucle d'événements).
pytestmark = pytest.mark.filterwarnings(
    "ignore:Proactor event loop:RuntimeWarning"
)

NOTEBOOKS = sorted((Path(__file__).parent.parent / "notebooks").glob("*.ipynb"))


def test_notebooks_exist():
    assert NOTEBOOKS, "aucun notebook trouvé dans notebooks/"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.stem for p in NOTEBOOKS])
def test_notebook_runs_without_error(path, tmp_path):
    notebook = nbformat.read(path, as_version=4)
    client = nbclient.NotebookClient(
        notebook,
        timeout=300,
        kernel_name="python3",
        resources={"metadata": {"path": str(tmp_path)}},
    )
    client.execute()
    codes = [c for c in notebook.cells if c.cell_type == "code"]
    assert codes and all(c.get("execution_count") for c in codes)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.stem for p in NOTEBOOKS])
def test_notebook_is_saved_with_its_results(path):
    notebook = nbformat.read(path, as_version=4)
    codes = [c for c in notebook.cells if c.cell_type == "code"]
    assert any(c.get("outputs") for c in codes)
    for cell in codes:
        assert all(o.output_type != "error" for o in cell.get("outputs", []))
