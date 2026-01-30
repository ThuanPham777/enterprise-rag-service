"""
Document loaders package.
Provides unified interface for loading various document formats.
"""

from .base_loader import (
    BaseLoader,
    LoadedDocument,
    DocumentMetadata,
    DocumentChunk
)
from .registry import (
    LoaderRegistry,
    loader_registry,
    load_document,
    get_supported_extensions
)

# Individual loaders
from .pdf_loader import PDFLoader, load_pdf
from .docx_loader import DocxLoader
from .excel_loader import ExcelLoader, CSVLoader
from .html_loader import HTMLLoader
from .pptx_loader import PowerPointLoader
from .text_loader import TextLoader, MarkdownLoader
from .markdown_loader import load_markdown

__all__ = [
    # Base classes
    'BaseLoader',
    'LoadedDocument',
    'DocumentMetadata',
    'DocumentChunk',

    # Registry
    'LoaderRegistry',
    'loader_registry',
    'load_document',
    'get_supported_extensions',

    # Loaders
    'PDFLoader',
    'DocxLoader',
    'ExcelLoader',
    'CSVLoader',
    'HTMLLoader',
    'PowerPointLoader',
    'TextLoader',
    'MarkdownLoader',

    # Legacy functions
    'load_pdf',
    'load_markdown',
]
