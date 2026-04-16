"""
BugSense AI — Context Builder: Call Graph
Phase 1, Week 5-6

Builds a directed call graph across a codebase:
- Parses all function calls from AST
- Builds an adjacency list: caller → [callees]
- Computes impact radius (what breaks if X changes)
- Detects circular dependencies
"""

import ast as pyast
import logging
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("bugsense.call_graph")

# ─────────────────────────────────────────────
# DATA MODELS
# ─────────────────────────────────────────────
@dataclass
class CallEdge:
    caller:      str           # "file.py::ClassName.method_name"
    callee:      str           # "file.py::function_name"
    call_line:   int
    call_type:   str           # direct | method | super | dynamic

@dataclass
class CallGraph:
    # Adjacency list: caller → set of callees
    edges: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    # Reverse: callee → set of callers
    reverse_edges: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    # All known nodes
    nodes: set[str] = field(default_factory=set)

    def add_edge(self, caller: str, callee: str) -> None:
        self.edges[caller].add(callee)
        self.reverse_edges[callee].add(caller)
        self.nodes.add(caller)
        self.nodes.add(callee)

    def get_callees(self, node: str) -> set[str]:
        """Functions that `node` calls."""
        return self.edges.get(node, set())

    def get_callers(self, node: str) -> set[str]:
        """Functions that call `node`."""
        return self.reverse_edges.get(node, set())

    def impact_radius(self, node: str, max_depth: int = 5) -> dict[str, int]:
        """
        BFS to find all nodes affected if `node` changes.
        Returns {node_id: depth} dict — depth = how many hops away.
        """
        visited: dict[str, int] = {}
        queue   = deque([(node, 0)])

        while queue:
            current, depth = queue.popleft()
            if current in visited or depth > max_depth:
                continue
            visited[current] = depth
            for caller in self.get_callers(current):
                if caller not in visited:
                    queue.append((caller, depth + 1))

        visited.pop(node, None)  # exclude the node itself
        return visited

    def find_cycles(self) -> list[list[str]]:
        """Detect cycles using DFS (Tarjan's SCC simplified)."""
        visited = set()
        rec_stack = set()
        cycles = []

        def dfs(node: str, path: list[str]) -> None:
            visited.add(node)
            rec_stack.add(node)
            path.append(node)

            for neighbor in self.edges.get(node, set()):
                if neighbor not in visited:
                    dfs(neighbor, path)
                elif neighbor in rec_stack:
                    # Found a cycle — extract it
                    cycle_start = path.index(neighbor)
                    cycles.append(path[cycle_start:])

            path.pop()
            rec_stack.discard(node)

        for node in self.nodes:
            if node not in visited:
                dfs(node, [])

        return cycles

    def stats(self) -> dict:
        return {
            "total_nodes":    len(self.nodes),
            "total_edges":    sum(len(v) for v in self.edges.values()),
            "max_fan_out":    max((len(v) for v in self.edges.values()), default=0),
            "max_fan_in":     max((len(v) for v in self.reverse_edges.values()), default=0),
            "isolated_nodes": len([n for n in self.nodes if not self.edges.get(n) and not self.reverse_edges.get(n)]),
        }

# ─────────────────────────────────────────────
# PYTHON CALL EXTRACTOR
# ─────────────────────────────────────────────
class PythonCallExtractor(pyast.NodeVisitor):
    """
    Walks Python AST and extracts function call relationships.
    Tracks current class/function scope to build qualified node IDs.
    """

    def __init__(self, file_path: str):
        self.file_path     = file_path
        self.scope_stack: list[str] = []
        self.edges: list[tuple[str, str, int]] = []  # (caller, callee, line)

    def _current_scope(self) -> str:
        return "::".join([self.file_path] + self.scope_stack) if self.scope_stack else self.file_path

    def _qualified_name(self, node) -> Optional[str]:
        """Try to get a qualified name from a Call node's func."""
        if isinstance(node, pyast.Name):
            return node.id
        elif isinstance(node, pyast.Attribute):
            try:
                return pyast.unparse(node)
            except Exception:
                return node.attr
        return None

    def visit_FunctionDef(self, node):
        self.scope_stack.append(node.name)
        self.generic_visit(node)
        self.scope_stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.scope_stack.append(node.name)
        self.generic_visit(node)
        self.scope_stack.pop()

    def visit_Call(self, node):
        caller = self._current_scope()
        callee_name = self._qualified_name(node.func)

        if callee_name:
            self.edges.append((caller, callee_name, node.lineno))

        self.generic_visit(node)

def extract_python_calls(source: str, file_path: str) -> list[tuple[str, str, int]]:
    """Return list of (caller_id, callee_name, line)."""
    try:
        tree = pyast.parse(source)
    except SyntaxError:
        return []
    extractor = PythonCallExtractor(file_path)
    extractor.visit(tree)
    return extractor.edges

# ─────────────────────────────────────────────
# CALL GRAPH BUILDER
# ─────────────────────────────────────────────
def build_call_graph(
    files: dict[str, str],       # {file_path: source_code}
    language: str = "python",
) -> CallGraph:
    """
    Build a CallGraph from a dict of {file_path: source}.
    Currently supports Python; other languages via tree-sitter in Phase 2.
    """
    graph = CallGraph()

    # Step 1: Extract all defined function names → build a lookup table
    defined_functions: dict[str, str] = {}  # short_name → qualified_id

    for file_path, source in files.items():
        if not file_path.endswith(".py"):
            continue
        try:
            tree = pyast.parse(source)
        except SyntaxError:
            continue
        for node in pyast.walk(tree):
            if isinstance(node, (pyast.FunctionDef, pyast.AsyncFunctionDef)):
                qualified = f"{file_path}::{node.name}"
                defined_functions[node.name] = qualified
                graph.nodes.add(qualified)

    # Step 2: Extract calls and resolve to qualified IDs
    for file_path, source in files.items():
        if not file_path.endswith(".py"):
            continue
        raw_edges = extract_python_calls(source, file_path)

        for caller_id, callee_name, line in raw_edges:
            # Try to resolve callee to a known function
            # Strip attribute access: "self.foo" → "foo"
            short_name = callee_name.split(".")[-1]
            callee_id  = defined_functions.get(short_name, callee_name)

            graph.add_edge(caller_id, callee_id)

    logger.info(f"Call graph built: {graph.stats()}")
    return graph

# ─────────────────────────────────────────────
# HELPER: Format impact report
# ─────────────────────────────────────────────
def format_impact_report(graph: CallGraph, changed_node: str) -> dict:
    """
    Given a node that changed, compute the full impact.
    Returns structured dict for logging / storage.
    """
    impact = graph.impact_radius(changed_node, max_depth=6)
    direct_callers   = [n for n, d in impact.items() if d == 1]
    indirect_callers = [n for n, d in impact.items() if d > 1]

    severity = "low"
    if len(impact) > 20:
        severity = "critical"
    elif len(impact) > 10:
        severity = "high"
    elif len(impact) > 3:
        severity = "medium"

    return {
        "changed_node":      changed_node,
        "total_affected":    len(impact),
        "direct_callers":    direct_callers,
        "indirect_callers":  indirect_callers,
        "max_depth_reached": max(impact.values(), default=0),
        "severity":          severity,
    }
