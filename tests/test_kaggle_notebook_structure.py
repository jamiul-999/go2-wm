import ast
import json
from pathlib import Path

NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "03_go2_full_research_pipeline_kaggle.ipynb"
)


def test_kaggle_notebook_code_cells_parse():
    notebook = json.loads(NOTEBOOK.read_text())
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code_cells
    for index, cell in enumerate(code_cells):
        ast.parse("".join(cell["source"]), filename=f"notebook-code-cell-{index}")


def test_common_candidate_predictor_mapping_is_defined_before_optional_stage():
    notebook = json.loads(NOTEBOOK.read_text())
    source = "".join(notebook["cells"][16]["source"])
    tree = ast.parse(source, filename="kaggle-common-candidate-cell")

    mapping_line = next(
        node.lineno
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "model_kinds" for target in node.targets)
    )
    optional_depth_line = next(
        node.lineno
        for node in tree.body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "RUN_DEPTH_ONLY_ABLATION"
    )
    common_stage = next(
        node
        for node in tree.body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "RUN_COMMON_CANDIDATE_COMPARISON"
    )

    assert mapping_line < optional_depth_line < common_stage.lineno
