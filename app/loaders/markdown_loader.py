"""
Enhanced Markdown loader - re-exports from text_loader for backward compatibility.
"""
from .text_loader import MarkdownLoader

# Backward compatibility function
def load_markdown(path: str) -> str:
    """Legacy function for backward compatibility."""
    loader = MarkdownLoader()
    doc = loader.load(path)
    return doc.content
