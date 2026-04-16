"""
BugSense AI — Context Builder: AST Parser
Phase 1, Week 5-6

Parses source code into AST and extracts:
- Functions / classes / methods
- Import/dependency relationships
- Complexity metrics (cyclomatic, LOC)

Uses tree-sitter for multi-language support (Python, TS/JS, Java, Go)
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger("bugsense.ast_parser")

# ─────────────────────────────────────────────
# DATA MODELS
# ─────────────────────────────────────────────
@dataclass
class FunctionNode:
    name: str
    file_path: str
    start_line: int
    end_line: int
    language: str
    parameters: list[str]
    return_type: Optional[str]
    is_async: bool
    decorators: list[str]
    docstring: Optional[str]
    # Complexity
    cyclomatic_complexity: int = 1
    lines_of_code: int = 0
    nesting_depth: int = 0
    body_hash: str = ""  # hash of function body for change detection

@dataclass
class ClassNode:
    name: str
    file_path: str
    start_line: int
    end_line: int
    language: str
    methods: list[str]
    base_classes: list[str]
    decorators: list[str]

@dataclass
class ImportNode:
    source_file: str
    imported_module: str
    imported_names: list[str]
    is_external: bool              # True = third-party, False = internal

@dataclass
class FileAST:
    file_path: str
    language: str
    functions: list[FunctionNode]
    classes: list[ClassNode]
    imports: list[ImportNode]
    total_lines: int
    complexity_total: int          # sum of all function complexities

# ─────────────────────────────────────────────
# TREE-SITTER PARSER ENGINE
# ─────────────────────────────────────────────
try:
    import tree_sitter_python as tspython
    import tree_sitter_javascript as tsjs
    import tree_sitter_typescript as tsts
    import tree_sitter_java as tsjava
    from tree_sitter import Language, Parser

    PYTHON_LANG  = Language(tspython.language())
    JS_LANG      = Language(tsjs.language())
    TS_LANG      = Language(tsts.language_typescript())
    JAVA_LANG    = Language(tsjava.language())
    TREE_SITTER_AVAILABLE = True
except ImportError:
    TREE_SITTER_AVAILABLE = False
    logger.warning("tree-sitter not installed. AST parsing will use fallback mode.")

LANGUAGE_MAP = {
    ".py":   ("python",     lambda: PYTHON_LANG if TREE_SITTER_AVAILABLE else None),
    ".js":   ("javascript", lambda: JS_LANG     if TREE_SITTER_AVAILABLE else None),
    ".ts":   ("typescript", lambda: TS_LANG     if TREE_SITTER_AVAILABLE else None),
    ".tsx":  ("typescript", lambda: TS_LANG     if TREE_SITTER_AVAILABLE else None),
    ".java": ("java",       lambda: JAVA_LANG   if TREE_SITTER_AVAILABLE else None),
}

# ─────────────────────────────────────────────
# COMPLEXITY CALCULATOR
# ─────────────────────────────────────────────

# Decision points that increase cyclomatic complexity
DECISION_KEYWORDS_PYTHON = {"if", "elif", "for", "while", "except", "with", "assert", "and", "or"}
DECISION_KEYWORDS_JS     = {"if", "else", "for", "while", "switch", "case", "catch", "&&", "||", "?"}
DECISION_KEYWORDS_JAVA   = {"if", "else", "for", "while", "switch", "case", "catch", "&&", "||", "?"}

LANG_KEYWORDS = {
    "python":     DECISION_KEYWORDS_PYTHON,
    "javascript": DECISION_KEYWORDS_JS,
    "typescript": DECISION_KEYWORDS_JS,
    "java":       DECISION_KEYWORDS_JAVA,
}

def compute_cyclomatic(body: str, language: str) -> int:
    """Approximate cyclomatic complexity from function body text."""
    keywords = LANG_KEYWORDS.get(language, DECISION_KEYWORDS_PYTHON)
    count = 1  # Base complexity
    tokens = body.split()
    for token in tokens:
        clean = token.rstrip(":(").lstrip("(")
        if clean in keywords:
            count += 1
    return min(count, 100)  # Cap at 100

def compute_nesting(body: str, language: str) -> int:
    """Estimate maximum nesting depth."""
    max_depth = 0
    current_depth = 0
    indent_stack = [0]

    if language == "python":
        for line in body.split("\n"):
            stripped = line.lstrip()
            if not stripped:
                continue
            indent = len(line) - len(stripped)
            while indent_stack and indent <= indent_stack[-1]:
                if len(indent_stack) > 1:
                    indent_stack.pop()
                    current_depth -= 1
                else:
                    break
            if stripped.startswith(("if ", "for ", "while ", "with ", "try:", "def ", "class ")):
                indent_stack.append(indent)
                current_depth += 1
                max_depth = max(max_depth, current_depth)
    else:
        # Brace-based: count brace depth
        for char in body:
            if char == "{":
                current_depth += 1
                max_depth = max(max_depth, current_depth)
            elif char == "}":
                current_depth = max(0, current_depth - 1)

    return max_depth

# ─────────────────────────────────────────────
# PYTHON PARSER (stdlib ast fallback)
# ─────────────────────────────────────────────
import ast as pyast
import hashlib

def parse_python(source: str, file_path: str) -> FileAST:
    """Parse Python source using stdlib ast module."""
    functions: list[FunctionNode] = []
    classes:   list[ClassNode]   = []
    imports:   list[ImportNode]  = []

    try:
        tree = pyast.parse(source)
    except SyntaxError as e:
        logger.warning(f"Python SyntaxError in {file_path}: {e}")
        return FileAST(file_path, "python", [], [], [], source.count("\n") + 1, 0)

    lines = source.split("\n")

    for node in pyast.walk(tree):
        # ── Functions & Async Functions ──
        if isinstance(node, (pyast.FunctionDef, pyast.AsyncFunctionDef)):
            start = node.lineno
            end   = getattr(node, "end_lineno", start)
            body_lines = lines[start - 1 : end]
            body_text  = "\n".join(body_lines)
            body_hash  = hashlib.md5(body_text.encode()).hexdigest()

            # Extract docstring
            docstring = pyast.get_docstring(node)

            # Parameters
            params = [arg.arg for arg in node.args.args]

            # Return annotation
            ret_type = None
            if node.returns:
                try:
                    ret_type = pyast.unparse(node.returns)
                except Exception:
                    pass

            fn = FunctionNode(
                name=node.name,
                file_path=file_path,
                start_line=start,
                end_line=end,
                language="python",
                parameters=params,
                return_type=ret_type,
                is_async=isinstance(node, pyast.AsyncFunctionDef),
                decorators=[pyast.unparse(d) for d in node.decorator_list],
                docstring=docstring,
                cyclomatic_complexity=compute_cyclomatic(body_text, "python"),
                lines_of_code=end - start + 1,
                nesting_depth=compute_nesting(body_text, "python"),
                body_hash=body_hash,
            )
            functions.append(fn)

        # ── Classes ──
        elif isinstance(node, pyast.ClassDef):
            method_names = [
                n.name for n in pyast.walk(node)
                if isinstance(n, (pyast.FunctionDef, pyast.AsyncFunctionDef))
            ]
            base_names = []
            for base in node.bases:
                try:
                    base_names.append(pyast.unparse(base))
                except Exception:
                    pass

            cls = ClassNode(
                name=node.name,
                file_path=file_path,
                start_line=node.lineno,
                end_line=getattr(node, "end_lineno", node.lineno),
                language="python",
                methods=method_names,
                base_classes=base_names,
                decorators=[pyast.unparse(d) for d in node.decorator_list],
            )
            classes.append(cls)

        # ── Imports ──
        elif isinstance(node, pyast.Import):
            for alias in node.names:
                imports.append(ImportNode(
                    source_file=file_path,
                    imported_module=alias.name,
                    imported_names=[alias.asname or alias.name],
                    is_external=not alias.name.startswith("."),
                ))

        elif isinstance(node, pyast.ImportFrom):
            module = node.module or ""
            is_relative = node.level and node.level > 0
            names = [alias.name for alias in node.names]
            imports.append(ImportNode(
                source_file=file_path,
                imported_module=module,
                imported_names=names,
                is_external=not is_relative and not module.startswith("."),
            ))

    complexity_total = sum(f.cyclomatic_complexity for f in functions)

    return FileAST(
        file_path=file_path,
        language="python",
        functions=functions,
        classes=classes,
        imports=imports,
        total_lines=source.count("\n") + 1,
        complexity_total=complexity_total,
    )

# ─────────────────────────────────────────────
# GENERIC TREE-SITTER PARSER
# ─────────────────────────────────────────────
def parse_with_treesitter(source: str, file_path: str, language: str) -> Optional[FileAST]:
    """Generic parser using tree-sitter. Returns None if tree-sitter unavailable."""
    if not TREE_SITTER_AVAILABLE:
        return None

    ext = Path(file_path).suffix
    lang_fn = LANGUAGE_MAP.get(ext, ("unknown", lambda: None))[1]
    ts_lang = lang_fn()
    if ts_lang is None:
        return None

    parser = Parser(ts_lang)
    tree   = parser.parse(source.encode())

    functions: list[FunctionNode] = []
    classes:   list[ClassNode]   = []
    imports:   list[ImportNode]  = []
    lines = source.split("\n")

    def traverse(node, depth=0):
        # Function declarations (works for JS/TS/Java)
        if node.type in ("function_declaration", "method_definition", "function_expression",
                         "arrow_function", "method_declaration", "constructor_declaration"):
            name_node = node.child_by_field_name("name")
            fn_name   = name_node.text.decode() if name_node else "<anonymous>"
            start     = node.start_point[0] + 1
            end       = node.end_point[0] + 1
            body_text = "\n".join(lines[start - 1 : end])
            body_hash = hashlib.md5(body_text.encode()).hexdigest()

            fn = FunctionNode(
                name=fn_name,
                file_path=file_path,
                start_line=start,
                end_line=end,
                language=language,
                parameters=[],
                return_type=None,
                is_async="async" in (node.parent.type if node.parent else ""),
                decorators=[],
                docstring=None,
                cyclomatic_complexity=compute_cyclomatic(body_text, language),
                lines_of_code=end - start + 1,
                nesting_depth=compute_nesting(body_text, language),
                body_hash=body_hash,
            )
            functions.append(fn)

        # Class declarations
        elif node.type in ("class_declaration", "class_definition"):
            name_node = node.child_by_field_name("name")
            cls_name  = name_node.text.decode() if name_node else "AnonymousClass"
            cls = ClassNode(
                name=cls_name,
                file_path=file_path,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                language=language,
                methods=[],
                base_classes=[],
                decorators=[],
            )
            classes.append(cls)

        for child in node.children:
            traverse(child, depth + 1)

    traverse(tree.root_node)

    return FileAST(
        file_path=file_path,
        language=language,
        functions=functions,
        classes=classes,
        imports=imports,
        total_lines=source.count("\n") + 1,
        complexity_total=sum(f.cyclomatic_complexity for f in functions),
    )

# ─────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────
def parse_file(file_path: str, source: str) -> Optional[FileAST]:
    """
    Parse a source file into a FileAST.
    Automatically selects the best parser for the language.
    """
    ext = Path(file_path).suffix.lower()
    lang_info = LANGUAGE_MAP.get(ext)

    if not lang_info:
        logger.debug(f"Unsupported file type: {ext} ({file_path})")
        return None

    language, _ = lang_info

    if language == "python":
        # Python: prefer stdlib ast (more accurate for Python)
        return parse_python(source, file_path)
    else:
        # Other languages: try tree-sitter
        result = parse_with_treesitter(source, file_path, language)
        if result is None:
            logger.warning(f"tree-sitter unavailable for {language}, skipping {file_path}")
        return result

def summarize_ast(ast: FileAST) -> dict:
    """Return a concise summary dict for logging/storage."""
    high_complexity = [
        {"name": f.name, "complexity": f.cyclomatic_complexity, "loc": f.lines_of_code}
        for f in ast.functions
        if f.cyclomatic_complexity > 10
    ]
    return {
        "file_path":          ast.file_path,
        "language":           ast.language,
        "total_lines":        ast.total_lines,
        "function_count":     len(ast.functions),
        "class_count":        len(ast.classes),
        "import_count":       len(ast.imports),
        "complexity_total":   ast.complexity_total,
        "high_complexity_fns": high_complexity,
    }
