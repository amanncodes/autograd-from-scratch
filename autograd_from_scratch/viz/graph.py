"""Print a computation graph as text or as Graphviz DOT source."""


def format_graph(root):
    """One line per node, inputs first, with its value and gradient."""
    order = root.topological_order()
    ids = {node: f"n{i}" for i, node in enumerate(order)}
    rows = []
    for node in order:
        args = ", ".join(ids[p] for p in node.parents)
        source = f"{node.op}({args})" if node.parents else "input"
        rows.append((ids[node], node.label, source, node.data, node.grad))

    label_w = max(5, *(len(r[1]) for r in rows))
    source_w = max(6, *(len(r[2]) for r in rows))
    header = (
        f"{'id':<5} {'label':<{label_w}} {'source':<{source_w}} "
        f"{'data':>12} {'grad':>12}"
    )
    lines = [header]
    for node_id, label, source, data, grad in rows:
        lines.append(
            f"{node_id:<5} {label:<{label_w}} {source:<{source_w}} "
            f"{data:>12.6g} {grad:>12.6g}"
        )
    return "\n".join(lines)


def _escape(text):
    """Escape characters that have a meaning inside a DOT record label."""
    for char in '\\"{}|<>':
        text = text.replace(char, "\\" + char)
    return text


def to_dot(root):
    """Graphviz DOT source for the graph. No Graphviz install is needed."""
    order = root.topological_order()
    ids = {node: f"n{i}" for i, node in enumerate(order)}
    lines = ["digraph G {", "  rankdir=LR;", "  node [shape=record];"]
    for node in order:
        name = ids[node]
        label = f"data {node.data:.6g} | grad {node.grad:.6g}"
        if node.label:
            label = f"{_escape(node.label)} | {label}"
        lines.append(f'  {name} [label="{label}"];')
        if node.parents:
            lines.append(f'  {name}_op [label="{node.op}", shape=circle];')
            lines.append(f"  {name}_op -> {name};")
            for parent in node.parents:
                lines.append(f"  {ids[parent]} -> {name}_op;")
    lines.append("}")
    return "\n".join(lines)
