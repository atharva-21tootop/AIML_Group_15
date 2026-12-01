"""
Headless Notebook Executor for SmartInventory_Exam_Copy.
Executes all 5 notebooks sequentially, populates cell outputs, and verifies 100% success.
"""

import os
import sys
import json
import io
import ast
import base64
import contextlib
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NOTEBOOKS_DIR = os.path.join(BASE_DIR, "notebooks")


def execute_notebook(nb_filename):
    print(f"\n{'='*60}\nExecuting {nb_filename}...\n{'='*60}", flush=True)
    nb_path = os.path.join(NOTEBOOKS_DIR, nb_filename)
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    
    exec_globals = {
        "__file__": nb_path,
        "__name__": "__main__",
    }
    
    orig_cwd = os.getcwd()
    os.chdir(NOTEBOOKS_DIR)
    
    execution_count = 1
    try:
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            
            source = "".join(cell["source"])
            clean_lines = [l for l in source.split("\n") if not l.strip().startswith("%")]
            clean_source = "\n".join(clean_lines)
            
            print(f"  -> Running cell {idx+1}/{len(nb['cells'])}...", flush=True)
            stdout_capture = io.StringIO()
            outputs = []
            
            try:
                plt.close('all')
                parsed = ast.parse(clean_source)
                last_expr = None
                if parsed.body and isinstance(parsed.body[-1], ast.Expr):
                    last_expr = parsed.body.pop()

                with contextlib.redirect_stdout(stdout_capture):
                    if parsed.body:
                        tree = compile(parsed, f"<{nb_filename}_cell_{idx}>", "exec")
                        exec(tree, exec_globals)
                    
                    eval_val = None
                    if last_expr is not None:
                        expr_ast = ast.Expression(last_expr.value)
                        eval_val = eval(compile(expr_ast, f"<{nb_filename}_cell_{idx}_eval>", "eval"), exec_globals)

                stdout_text = stdout_capture.getvalue()
                if stdout_text:
                    outputs.append({
                        "name": "stdout",
                        "output_type": "stream",
                        "text": stdout_text.splitlines(keepends=True)
                    })

                # Capture Matplotlib figures
                for fignum in plt.get_fignums():
                    fig = plt.figure(fignum)
                    buf = io.BytesIO()
                    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
                    buf.seek(0)
                    b64_png = base64.b64encode(buf.read()).decode("utf-8")
                    outputs.append({
                        "output_type": "display_data",
                        "data": {
                            "image/png": b64_png,
                            "text/plain": [f"<Figure size {fig.get_size_inches().tolist()} with {len(fig.axes)} Axes>"]
                        },
                        "metadata": {}
                    })
                plt.close('all')

                # Capture evaluated expression (e.g. DataFrame)
                if eval_val is not None:
                    data_dict = {}
                    if hasattr(eval_val, "_repr_html_"):
                        data_dict["text/html"] = [eval_val._repr_html_()]
                    elif hasattr(eval_val, "to_html"):
                        data_dict["text/html"] = [eval_val.to_html()]
                    
                    data_dict["text/plain"] = [repr(eval_val) if not hasattr(eval_val, "to_string") else eval_val.to_string()]
                    
                    outputs.append({
                        "output_type": "execute_result",
                        "execution_count": execution_count,
                        "data": data_dict,
                        "metadata": {}
                    })
                
                cell["execution_count"] = execution_count
                cell["outputs"] = outputs
                execution_count += 1
                
            except Exception as e:
                err_msg = traceback.format_exc()
                print(f"[ERROR in Cell {idx}]: {e}", flush=True)
                cell["outputs"] = [{
                    "ename": type(e).__name__,
                    "evalue": str(e),
                    "output_type": "error",
                    "traceback": err_msg.splitlines(keepends=True)
                }]
                raise e
                
        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=2)
        print(f"[SUCCESS] {nb_filename} executed and saved with outputs.", flush=True)
        
    finally:
        os.chdir(orig_cwd)


def main():
    if len(sys.argv) > 1:
        notebooks = [sys.argv[1]]
    else:
        notebooks = [
            "01_Data_Collection_and_EDA.ipynb",
            "02_Data_Preprocessing.ipynb",
            "03_Model_Training.ipynb",
            "04_Model_Evaluation.ipynb",
            "05_Inventory_Optimization.ipynb",
            "06_Classification_Algorithms.ipynb"
        ]
    for nb in notebooks:
        execute_notebook(nb)
    print("\n" + "=" * 60, flush=True)
    print(f"All {len(notebooks)} SmartInventory_Exam_Copy notebooks executed cleanly!", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
