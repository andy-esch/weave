"""Configuration constants for the ingestion service."""

# Supported file extensions for code ingestion
SUPPORTED_EXTENSIONS = {
    # Python
    ".py",
    # JavaScript/TypeScript
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    # Compiled languages
    ".java",
    ".cpp",
    ".c",
    ".h",
    ".hpp",
    ".go",
    ".rs",
    ".cs",
    ".swift",
    ".kt",
    ".scala",
    # Scripting languages
    ".rb",
    ".php",
    ".r",
    ".sh",
    # Data/config formats
    ".sql",
    ".yaml",
    ".yml",
    ".json",
    ".xml",
    ".html",
    ".css",
    # Documentation
    ".md",
    ".txt",
}

# Patterns to exclude from processing
EXCLUDED_PATTERNS = {
    # Version control
    ".git",
    ".svn",
    ".hg",
    # Python artifacts
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".tox",
    "coverage",
    ".coverage",
    # JavaScript/Node.js artifacts
    "node_modules",
    ".nyc_output",
    # Virtual environments
    ".venv",
    "venv",
    # Environment files
    ".env",
    # Build artifacts
    "dist",
    "build",
    "target",
    "bin",
    "obj",
    # System files
    ".DS_Store",
}

# Language-specific extension mappings for chunking strategies
JAVASCRIPT_EXTENSIONS = {".js", ".ts", ".tsx", ".jsx"}
CLASS_BASED_EXTENSIONS = {".java", ".cs", ".kt", ".scala", ".swift"}
FUNCTION_BASED_EXTENSIONS = {".cpp", ".c", ".h", ".hpp", ".go", ".rs"}
