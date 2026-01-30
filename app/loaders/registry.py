"""
Document loader registry and factory.
Automatically selects the appropriate loader based on file extension.
"""
from pathlib import Path
from typing import Dict, Type, Optional, List
import logging

from .base_loader import BaseLoader, LoadedDocument
from .pdf_loader import PDFLoader
from .docx_loader import DocxLoader
from .excel_loader import ExcelLoader, CSVLoader
from .html_loader import HTMLLoader
from .pptx_loader import PowerPointLoader
from .text_loader import TextLoader, MarkdownLoader

logger = logging.getLogger(__name__)


class LoaderRegistry:
    """Registry for document loaders with automatic selection."""

    def __init__(self):
        self._loaders: Dict[str, Type[BaseLoader]] = {}
        self._instances: Dict[str, BaseLoader] = {}
        self._register_default_loaders()

    def _register_default_loaders(self):
        """Register all built-in loaders."""
        # PDF
        self.register('.pdf', PDFLoader)

        # Word documents
        self.register('.docx', DocxLoader)
        self.register('.doc', DocxLoader)

        # Excel
        self.register('.xlsx', ExcelLoader)
        self.register('.xls', ExcelLoader)

        # CSV
        self.register('.csv', CSVLoader)
        self.register('.tsv', CSVLoader)

        # HTML
        self.register('.html', HTMLLoader)
        self.register('.htm', HTMLLoader)
        self.register('.xhtml', HTMLLoader)

        # PowerPoint
        self.register('.pptx', PowerPointLoader)
        self.register('.ppt', PowerPointLoader)

        # Markdown
        self.register('.md', MarkdownLoader)
        self.register('.markdown', MarkdownLoader)
        self.register('.mdown', MarkdownLoader)

        # Plain text
        self.register('.txt', TextLoader)
        self.register('.text', TextLoader)
        self.register('.log', TextLoader)
        self.register('.rst', TextLoader)

        # Config files
        self.register('.json', TextLoader)
        self.register('.yaml', TextLoader)
        self.register('.yml', TextLoader)
        self.register('.xml', TextLoader)

    def register(self, extension: str, loader_class: Type[BaseLoader]):
        """Register a loader for a file extension."""
        ext = extension.lower() if extension.startswith('.') else f'.{extension}'
        self._loaders[ext] = loader_class

    def get_loader(self, file_path: str) -> BaseLoader:
        """Get the appropriate loader for a file."""
        path = Path(file_path)
        ext = path.suffix.lower()

        if ext not in self._loaders:
            raise ValueError(
                f"No loader registered for extension: {ext}. "
                f"Supported: {list(self._loaders.keys())}"
            )

        # Cache loader instances
        if ext not in self._instances:
            try:
                self._instances[ext] = self._loaders[ext]()
            except ImportError as e:
                logger.warning(f"Could not instantiate loader for {ext}: {e}")
                raise

        return self._instances[ext]

    def load(self, file_path: str) -> LoadedDocument:
        """Load a document using the appropriate loader."""
        loader = self.get_loader(file_path)
        return loader.load(file_path)

    def supported_extensions(self) -> List[str]:
        """Return list of all supported file extensions."""
        return list(self._loaders.keys())

    def is_supported(self, file_path: str) -> bool:
        """Check if a file type is supported."""
        ext = Path(file_path).suffix.lower()
        return ext in self._loaders


# Global registry instance
loader_registry = LoaderRegistry()


def load_document(file_path: str) -> LoadedDocument:
    """
    Load a document from the given path.
    Automatically selects the appropriate loader based on file extension.

    Args:
        file_path: Path to the document file

    Returns:
        LoadedDocument with content and metadata

    Raises:
        ValueError: If file type is not supported
        FileNotFoundError: If file does not exist
    """
    return loader_registry.load(file_path)


def get_supported_extensions() -> List[str]:
    """Get list of all supported file extensions."""
    return loader_registry.supported_extensions()
