# Binding arguments and notebook export

Graph node names do not have to match function parameter names. Use an explicit predecessor mapping (`predecessors={"param": "node_name"}`) — no wrapper decorators are needed:

```python
from pyautocausal import ExecutableGraph


def mean_value(values: list) -> float:
    return sum(values) / len(values)


graph = ExecutableGraph().create_input_node("observations", list)
graph.create_node("mean", mean_value, predecessors={"values": "observations"})
result = graph.run(observations=[1, 2, 3])
assert result.get("mean") == 2.0
```

The mapping direction is **function parameter → predecessor node name**. See the [pipeline guide](pipeline-guide.md) for multiple inputs, alternative predecessors, and multi-way routing (`RouterNode`).

## Making notebook exports portable

Keep node action functions at module scope with an importable module/name and inspectable source. Functions living inside any package listed in `NotebookExporter(..., portable_packages=("pyautocausal", ...))` are imported cleanly instead of inlined.

Notebook export requires the optional `[notebooks]` extra (`pip install 'pyautocausal[notebooks]'`). For headless CI/batch environments without Jupyter dependencies, call `export_outputs(graph, output_path=..., headless=True)` to emit `execution_report.json` and the Mermaid graph visualization only.
