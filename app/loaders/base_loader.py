"""
Base loader interface and document model for all document types.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from datetime import datetime
from pathlib import Path
import hashlib


@dataclass
class DocumentMetadata:
    """Metadata extracted from documents."""
    file_name: str
    file_type: str
    file_size: int
    file_path: str
    created_at: datetime = field(default_factory=datetime.now)
    page_count: Optional[int] = None
    title: Optional[str] = None
    author: Optional[str] = None
    subject: Optional[str] = None
    keywords: List[str] = field(default_factory=list)
    language: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_name": self.file_name,
            "file_type": self.file_type,
            "file_size": self.file_size,
            "file_path": self.file_path,
            "created_at": self.created_at.isoformat(),
            "page_count": self.page_count,
            "title": self.title,
            "author": self.author,
            "subject": self.subject,
            "keywords": self.keywords,
            "language": self.language,
            **self.extra
        }


@dataclass
class DocumentChunk:
    """Represents a chunk of a document with metadata."""
    content: str
    chunk_index: int
    start_char: int
    end_char: int
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadedDocument:
    """Represents a fully loaded document with content and metadata."""
    content: str
    metadata: DocumentMetadata
    sections: List[Dict[str, Any]] = field(default_factory=list)
    tables: List[Dict[str, Any]] = field(default_factory=list)
    images: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def content_hash(self) -> str:
        """Generate hash of content for deduplication."""
        return hashlib.sha256(self.content.encode()).hexdigest()

    @property
    def word_count(self) -> int:
        """Count words in document."""
        return len(self.content.split())


class BaseLoader(ABC):
    """Abstract base class for all document loaders."""

    supported_extensions: List[str] = []

    @abstractmethod
    def load(self, file_path: str) -> LoadedDocument:
        """Load a document from the given path."""
        pass

    @abstractmethod
    def extract_metadata(self, file_path: str) -> DocumentMetadata:
        """Extract metadata from the document."""
        pass

    def validate_file(self, file_path: str) -> bool:
        """Validate that the file exists and has supported extension."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        if path.suffix.lower() not in self.supported_extensions:
            raise ValueError(
                f"Unsupported file type: {path.suffix}. "
                f"Supported: {self.supported_extensions}"
            )
        return True

    def get_file_info(self, file_path: str) -> Dict[str, Any]:
        """Get basic file information."""
        path = Path(file_path)
        stat = path.stat()
        return {
            "file_name": path.name,
            "file_type": path.suffix.lower().lstrip('.'),
            "file_size": stat.st_size,
            "file_path": str(path.absolute()),
        }
