"""
Text preprocessing utilities for cleaning and normalizing documents.
Prepares text for optimal chunking and embedding.
"""
import re
import unicodedata
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class PreprocessingResult:
    """Result of text preprocessing."""
    text: str
    original_length: int
    processed_length: int
    changes_made: List[str]

    @property
    def compression_ratio(self) -> float:
        """How much the text was compressed."""
        if self.original_length == 0:
            return 0
        return 1 - (self.processed_length / self.original_length)


class TextPreprocessor:
    """
    Comprehensive text preprocessor for RAG applications.
    Cleans and normalizes text while preserving semantic meaning.
    """

    def __init__(
        self,
        remove_extra_whitespace: bool = True,
        normalize_unicode: bool = True,
        remove_special_chars: bool = False,
        lowercase: bool = False,
        remove_urls: bool = False,
        remove_emails: bool = False,
        remove_phone_numbers: bool = False,
        min_line_length: int = 3,
        remove_headers_footers: bool = True,
        fix_encoding_issues: bool = True,
        remove_page_numbers: bool = True,
        custom_replacements: Dict[str, str] = None
    ):
        """
        Initialize preprocessor with configuration.

        Args:
            remove_extra_whitespace: Collapse multiple whitespace
            normalize_unicode: Normalize Unicode characters
            remove_special_chars: Remove non-alphanumeric chars
            lowercase: Convert to lowercase
            remove_urls: Remove URL patterns
            remove_emails: Remove email patterns
            remove_phone_numbers: Remove phone patterns
            min_line_length: Remove lines shorter than this
            remove_headers_footers: Try to remove page headers/footers
            fix_encoding_issues: Fix common encoding problems
            remove_page_numbers: Remove standalone page numbers
            custom_replacements: Custom string replacements
        """
        self.remove_extra_whitespace = remove_extra_whitespace
        self.normalize_unicode = normalize_unicode
        self.remove_special_chars = remove_special_chars
        self.lowercase = lowercase
        self.remove_urls = remove_urls
        self.remove_emails = remove_emails
        self.remove_phone_numbers = remove_phone_numbers
        self.min_line_length = min_line_length
        self.remove_headers_footers = remove_headers_footers
        self.fix_encoding_issues = fix_encoding_issues
        self.remove_page_numbers = remove_page_numbers
        self.custom_replacements = custom_replacements or {}

        # Compile regex patterns
        self._compile_patterns()

    def _compile_patterns(self):
        """Compile regex patterns for efficiency."""
        self.patterns = {
            'url': re.compile(
                r'https?://(?:www\.)?[-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}'
                r'\b(?:[-a-zA-Z0-9()@:%_\+.~#?&/=]*)'
            ),
            'email': re.compile(
                r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
            ),
            'phone': re.compile(
                r'(?:\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
            ),
            'page_number': re.compile(
                r'^\s*(?:Page\s+)?(\d+)\s*(?:of\s+\d+)?\s*$',
                re.IGNORECASE | re.MULTILINE
            ),
            'multiple_newlines': re.compile(r'\n{3,}'),
            'multiple_spaces': re.compile(r'[ \t]{2,}'),
            'multiple_dots': re.compile(r'\.{4,}'),
            'header_footer': re.compile(
                r'^(?:(?:CONFIDENTIAL|DRAFT|Page \d+|©.*?\d{4}|All rights reserved).*?)$',
                re.IGNORECASE | re.MULTILINE
            ),
        }

        # Common encoding issues
        self.encoding_fixes = {
            'â€™': "'",
            'â€œ': '"',
            'â€': '"',
            'â€"': '—',
            'â€"': '–',
            'Ã©': 'é',
            'Ã¨': 'è',
            'Ã ': 'à',
            'Ã¢': 'â',
            'Ã´': 'ô',
            'Ã»': 'û',
            'Ã§': 'ç',
            'Ã¯': 'ï',
            'Ã«': 'ë',
            'Ã¼': 'ü',
            'â€¢': '•',
            'â€¦': '...',
            '\x00': '',
            '\ufeff': '',  # BOM
        }

    def preprocess(self, text: str) -> PreprocessingResult:
        """
        Apply all preprocessing steps to text.

        Args:
            text: Input text to preprocess

        Returns:
            PreprocessingResult with processed text and metadata
        """
        original_length = len(text)
        changes = []

        # Fix encoding issues first
        if self.fix_encoding_issues:
            text = self._fix_encoding(text)
            if len(text) != original_length:
                changes.append("fixed_encoding")

        # Normalize Unicode
        if self.normalize_unicode:
            text = self._normalize_unicode(text)
            changes.append("normalized_unicode")

        # Apply custom replacements
        if self.custom_replacements:
            text = self._apply_replacements(text)
            changes.append("custom_replacements")

        # Remove URLs
        if self.remove_urls:
            text, removed = self._remove_pattern(text, 'url')
            if removed:
                changes.append(f"removed_{removed}_urls")

        # Remove emails
        if self.remove_emails:
            text, removed = self._remove_pattern(text, 'email')
            if removed:
                changes.append(f"removed_{removed}_emails")

        # Remove phone numbers
        if self.remove_phone_numbers:
            text, removed = self._remove_pattern(text, 'phone')
            if removed:
                changes.append(f"removed_{removed}_phones")

        # Remove page numbers
        if self.remove_page_numbers:
            text = self.patterns['page_number'].sub('', text)
            changes.append("removed_page_numbers")

        # Remove headers/footers
        if self.remove_headers_footers:
            text = self._remove_headers_footers(text)
            changes.append("removed_headers_footers")

        # Remove short lines
        if self.min_line_length > 0:
            text = self._remove_short_lines(text)
            changes.append("removed_short_lines")

        # Clean whitespace
        if self.remove_extra_whitespace:
            text = self._clean_whitespace(text)
            changes.append("cleaned_whitespace")

        # Remove special characters
        if self.remove_special_chars:
            text = self._remove_special_chars(text)
            changes.append("removed_special_chars")

        # Lowercase
        if self.lowercase:
            text = text.lower()
            changes.append("lowercased")

        return PreprocessingResult(
            text=text.strip(),
            original_length=original_length,
            processed_length=len(text),
            changes_made=changes
        )

    def _fix_encoding(self, text: str) -> str:
        """Fix common encoding issues."""
        for bad, good in self.encoding_fixes.items():
            text = text.replace(bad, good)
        return text

    def _normalize_unicode(self, text: str) -> str:
        """Normalize Unicode characters."""
        # NFKC normalization - compatibility decomposition + canonical composition
        text = unicodedata.normalize('NFKC', text)
        return text

    def _apply_replacements(self, text: str) -> str:
        """Apply custom string replacements."""
        for old, new in self.custom_replacements.items():
            text = text.replace(old, new)
        return text

    def _remove_pattern(self, text: str, pattern_name: str) -> tuple:
        """Remove pattern matches from text."""
        pattern = self.patterns[pattern_name]
        matches = pattern.findall(text)
        text = pattern.sub(' ', text)
        return text, len(matches)

    def _remove_headers_footers(self, text: str) -> str:
        """Remove common header/footer patterns."""
        text = self.patterns['header_footer'].sub('', text)
        return text

    def _remove_short_lines(self, text: str) -> str:
        """Remove lines that are too short to be meaningful."""
        lines = text.split('\n')
        filtered = [
            line for line in lines
            if len(line.strip()) >= self.min_line_length or not line.strip()
        ]
        return '\n'.join(filtered)

    def _clean_whitespace(self, text: str) -> str:
        """Clean up excessive whitespace."""
        # Replace multiple spaces with single space
        text = self.patterns['multiple_spaces'].sub(' ', text)
        # Replace multiple newlines with double newline
        text = self.patterns['multiple_newlines'].sub('\n\n', text)
        # Clean up multiple dots (table of contents artifacts)
        text = self.patterns['multiple_dots'].sub('...', text)
        # Remove trailing whitespace from lines
        text = '\n'.join(line.rstrip() for line in text.split('\n'))
        return text

    def _remove_special_chars(self, text: str) -> str:
        """Remove special characters while preserving structure."""
        # Keep alphanumeric, basic punctuation, and whitespace
        allowed = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \n\t.,!?;:\'"()-')
        text = ''.join(c if c in allowed else ' ' for c in text)
        return text


class DocumentProcessor:
    """
    High-level document processor combining preprocessing, chunking, and metadata.
    """

    def __init__(
        self,
        preprocessor: TextPreprocessor = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        chunking_strategy: str = 'semantic'
    ):
        """
        Initialize document processor.

        Args:
            preprocessor: TextPreprocessor instance (uses default if None)
            chunk_size: Target chunk size
            chunk_overlap: Overlap between chunks
            chunking_strategy: Strategy for chunking
        """
        self.preprocessor = preprocessor or TextPreprocessor()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunking_strategy = chunking_strategy

    def process(
        self,
        text: str,
        metadata: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Process a document through the full pipeline.

        Args:
            text: Raw document text
            metadata: Document metadata

        Returns:
            Dictionary with processed text, chunks, and metadata
        """
        from .chunking import ChunkerFactory

        metadata = metadata or {}

        # Preprocess
        result = self.preprocessor.preprocess(text)

        # Chunk
        chunker = ChunkerFactory.create(
            strategy=self.chunking_strategy,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
        chunks = chunker.chunk(result.text, metadata)

        return {
            'processed_text': result.text,
            'chunks': chunks,
            'preprocessing': {
                'original_length': result.original_length,
                'processed_length': result.processed_length,
                'compression_ratio': result.compression_ratio,
                'changes': result.changes_made
            },
            'chunking': {
                'strategy': self.chunking_strategy,
                'chunk_count': len(chunks),
                'avg_chunk_size': sum(c.char_count for c in chunks) / len(chunks) if chunks else 0
            },
            'metadata': metadata
        }


# Convenience functions
def clean_text(text: str, **kwargs) -> str:
    """
    Clean text with default preprocessing.

    Args:
        text: Text to clean
        **kwargs: Preprocessing options

    Returns:
        Cleaned text
    """
    preprocessor = TextPreprocessor(**kwargs)
    result = preprocessor.preprocess(text)
    return result.text


def prepare_for_embedding(text: str) -> str:
    """
    Prepare text specifically for embedding.
    Uses conservative cleaning to preserve semantic content.

    Args:
        text: Text to prepare

    Returns:
        Text ready for embedding
    """
    preprocessor = TextPreprocessor(
        remove_extra_whitespace=True,
        normalize_unicode=True,
        fix_encoding_issues=True,
        remove_special_chars=False,  # Keep special chars for context
        lowercase=False,  # Keep case for proper nouns
        remove_urls=False,  # URLs might be important
        remove_emails=False,
        min_line_length=1
    )
    return preprocessor.preprocess(text).text
