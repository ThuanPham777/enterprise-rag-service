"""
Advanced text chunking strategies for RAG applications.
Provides multiple chunking approaches optimized for different use cases.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable
import re
import logging

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """Represents a text chunk with metadata."""
    content: str
    index: int
    start_char: int
    end_char: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def char_count(self) -> int:
        return len(self.content)

    @property
    def word_count(self) -> int:
        return len(self.content.split())

    @property
    def token_estimate(self) -> int:
        """Rough estimate of token count (avg 4 chars per token)."""
        return len(self.content) // 4


class BaseChunker(ABC):
    """Abstract base class for text chunkers."""

    @abstractmethod
    def chunk(self, text: str, metadata: Dict[str, Any] = None) -> List[Chunk]:
        """Split text into chunks."""
        pass


class RecursiveChunker(BaseChunker):
    """
    Recursive character text splitter with smart boundaries.
    Tries to split at natural boundaries (paragraphs, sentences, words).
    """

    DEFAULT_SEPARATORS = [
        "\n\n\n",      # Multiple newlines (section breaks)
        "\n\n",        # Paragraph breaks
        "\n",          # Line breaks
        ". ",          # Sentences
        "? ",          # Questions
        "! ",          # Exclamations
        "; ",          # Semicolons
        ", ",          # Commas
        " ",           # Words
        ""             # Characters
    ]

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: List[str] = None,
        length_function: Callable[[str], int] = len,
        keep_separator: bool = True
    ):
        """
        Initialize recursive chunker.

        Args:
            chunk_size: Maximum size of each chunk
            chunk_overlap: Overlap between consecutive chunks for context
            separators: List of separators to try, in order of preference
            length_function: Function to measure chunk length
            keep_separator: Whether to keep separators in chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or self.DEFAULT_SEPARATORS
        self.length_function = length_function
        self.keep_separator = keep_separator

    def chunk(self, text: str, metadata: Dict[str, Any] = None) -> List[Chunk]:
        """Split text recursively at natural boundaries."""
        metadata = metadata or {}
        chunks = self._split_text(text, self.separators)

        return [
            Chunk(
                content=chunk,
                index=i,
                start_char=self._find_start_char(text, chunk, i, chunks),
                end_char=self._find_end_char(text, chunk, i, chunks),
                metadata={**metadata, "chunker": "recursive"}
            )
            for i, chunk in enumerate(chunks)
        ]

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text using separators."""
        final_chunks = []

        # Find the best separator
        separator = separators[-1]  # Default to last (most granular)
        new_separators = []

        for i, sep in enumerate(separators):
            if sep == "":
                separator = sep
                break
            if sep in text:
                separator = sep
                new_separators = separators[i + 1:]
                break

        # Split by the chosen separator
        if separator:
            splits = text.split(separator)
        else:
            splits = list(text)

        # Process splits
        good_splits = []
        for split in splits:
            if self.keep_separator and separator:
                split = split + separator if split != splits[-1] else split

            if self.length_function(split) < self.chunk_size:
                good_splits.append(split)
            else:
                # Merge accumulated good splits
                if good_splits:
                    merged = self._merge_splits(good_splits)
                    final_chunks.extend(merged)
                    good_splits = []

                # Recursively split this large piece
                if new_separators:
                    other_chunks = self._split_text(split, new_separators)
                    final_chunks.extend(other_chunks)
                else:
                    final_chunks.append(split)

        # Merge remaining good splits
        if good_splits:
            merged = self._merge_splits(good_splits)
            final_chunks.extend(merged)

        return final_chunks

    def _merge_splits(self, splits: List[str]) -> List[str]:
        """Merge splits into chunks with overlap."""
        merged = []
        current_doc = []
        current_length = 0

        for split in splits:
            split_length = self.length_function(split)

            if current_length + split_length > self.chunk_size and current_doc:
                # Save current chunk
                merged.append("".join(current_doc))

                # Keep overlap from end of current chunk
                while current_length > self.chunk_overlap and current_doc:
                    popped = current_doc.pop(0)
                    current_length -= self.length_function(popped)

            current_doc.append(split)
            current_length += split_length

        # Don't forget the last chunk
        if current_doc:
            merged.append("".join(current_doc))

        return merged

    def _find_start_char(self, text: str, chunk: str, index: int, chunks: List[str]) -> int:
        """Find the starting character position of a chunk."""
        if index == 0:
            return 0
        pos = 0
        for i in range(index):
            pos = text.find(chunks[i], pos)
            if pos != -1:
                pos += len(chunks[i]) - self.chunk_overlap
        return max(0, pos)

    def _find_end_char(self, text: str, chunk: str, index: int, chunks: List[str]) -> int:
        """Find the ending character position of a chunk."""
        start = self._find_start_char(text, chunk, index, chunks)
        return min(len(text), start + len(chunk))


class SemanticChunker(BaseChunker):
    """
    Semantic-aware chunker that respects document structure.
    Preserves sections, paragraphs, and logical groupings.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        respect_sections: bool = True,
        min_chunk_size: int = 100
    ):
        """
        Initialize semantic chunker.

        Args:
            chunk_size: Target size for each chunk
            chunk_overlap: Overlap between chunks
            respect_sections: Try to keep section content together
            min_chunk_size: Minimum chunk size to avoid tiny chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.respect_sections = respect_sections
        self.min_chunk_size = min_chunk_size

    def chunk(self, text: str, metadata: Dict[str, Any] = None) -> List[Chunk]:
        """Split text semantically respecting document structure."""
        metadata = metadata or {}

        # Detect document structure
        sections = self._detect_sections(text)

        if sections and self.respect_sections:
            chunks = self._chunk_by_sections(text, sections)
        else:
            chunks = self._chunk_by_paragraphs(text)

        return [
            Chunk(
                content=chunk_text,
                index=i,
                start_char=chunk_data.get('start', 0),
                end_char=chunk_data.get('end', len(chunk_text)),
                metadata={
                    **metadata,
                    "chunker": "semantic",
                    "section": chunk_data.get('section'),
                    "has_header": chunk_data.get('has_header', False)
                }
            )
            for i, (chunk_text, chunk_data) in enumerate(chunks)
        ]

    def _detect_sections(self, text: str) -> List[Dict[str, Any]]:
        """Detect section headers in text."""
        sections = []

        # Markdown headers
        md_pattern = r'^(#{1,6})\s+(.+)$'
        for match in re.finditer(md_pattern, text, re.MULTILINE):
            sections.append({
                'title': match.group(2).strip(),
                'level': len(match.group(1)),
                'start': match.start(),
                'end': match.end()
            })

        # Numbered sections
        numbered_pattern = r'^(\d+\.?\d*\.?\d*)\s+([A-Z][^\n]{2,60})$'
        for match in re.finditer(numbered_pattern, text, re.MULTILINE):
            sections.append({
                'title': match.group(2).strip(),
                'level': len(match.group(1).split('.')),
                'start': match.start(),
                'end': match.end()
            })

        # Sort by position
        sections.sort(key=lambda x: x['start'])

        return sections

    def _chunk_by_sections(self, text: str, sections: List[Dict]) -> List[tuple]:
        """Chunk text by sections while respecting size limits."""
        chunks = []

        for i, section in enumerate(sections):
            # Get section content
            start = section['start']
            end = sections[i + 1]['start'] if i + 1 < len(sections) else len(text)
            section_text = text[start:end].strip()

            if len(section_text) <= self.chunk_size:
                # Section fits in one chunk
                chunks.append((section_text, {
                    'start': start,
                    'end': end,
                    'section': section['title'],
                    'has_header': True
                }))
            else:
                # Split section into smaller chunks
                sub_chunks = self._split_large_section(
                    section_text,
                    section['title'],
                    start
                )
                chunks.extend(sub_chunks)

        # Handle content before first section
        if sections and sections[0]['start'] > 0:
            preamble = text[:sections[0]['start']].strip()
            if preamble and len(preamble) >= self.min_chunk_size:
                chunks.insert(0, (preamble, {
                    'start': 0,
                    'end': sections[0]['start'],
                    'section': None,
                    'has_header': False
                }))

        return chunks

    def _chunk_by_paragraphs(self, text: str) -> List[tuple]:
        """Chunk text by paragraphs when no sections detected."""
        paragraphs = re.split(r'\n\n+', text)
        chunks = []
        current_chunk = []
        current_length = 0
        current_start = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            para_length = len(para)

            if current_length + para_length + 1 <= self.chunk_size:
                current_chunk.append(para)
                current_length += para_length + 1
            else:
                # Save current chunk
                if current_chunk:
                    chunk_text = '\n\n'.join(current_chunk)
                    chunks.append((chunk_text, {
                        'start': current_start,
                        'end': current_start + len(chunk_text),
                        'section': None,
                        'has_header': False
                    }))

                # Start new chunk with overlap
                overlap_text = self._get_overlap_text(current_chunk)
                current_start = current_start + current_length - len(overlap_text)

                if overlap_text:
                    current_chunk = [overlap_text, para]
                    current_length = len(overlap_text) + para_length + 1
                else:
                    current_chunk = [para]
                    current_length = para_length

        # Don't forget last chunk
        if current_chunk:
            chunk_text = '\n\n'.join(current_chunk)
            chunks.append((chunk_text, {
                'start': current_start,
                'end': current_start + len(chunk_text),
                'section': None,
                'has_header': False
            }))

        return chunks

    def _split_large_section(self, text: str, section_title: str, base_start: int) -> List[tuple]:
        """Split a large section into smaller chunks."""
        chunks = []

        # Use recursive chunker for large sections
        recursive = RecursiveChunker(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
        sub_chunks = recursive.chunk(text)

        for i, chunk in enumerate(sub_chunks):
            prefix = f"[Section: {section_title}]\n\n" if i == 0 else f"[Section: {section_title} (cont.)]\n\n"
            chunks.append((
                prefix + chunk.content if i == 0 else chunk.content,
                {
                    'start': base_start + chunk.start_char,
                    'end': base_start + chunk.end_char,
                    'section': section_title,
                    'has_header': i == 0
                }
            ))

        return chunks

    def _get_overlap_text(self, chunks: List[str]) -> str:
        """Get text for overlap from previous chunks."""
        if not chunks:
            return ""

        # Get last paragraph(s) up to overlap size
        text = '\n\n'.join(chunks)
        if len(text) <= self.chunk_overlap:
            return text

        return text[-self.chunk_overlap:]


class SentenceChunker(BaseChunker):
    """
    Sentence-based chunker that keeps complete sentences.
    Uses multiple sentence boundary detection methods.
    """

    # Sentence ending patterns
    SENTENCE_ENDINGS = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 1,  # Number of sentences to overlap
        min_sentences: int = 1,
        max_sentences: int = 10
    ):
        """
        Initialize sentence chunker.

        Args:
            chunk_size: Maximum characters per chunk
            chunk_overlap: Number of sentences to overlap
            min_sentences: Minimum sentences per chunk
            max_sentences: Maximum sentences per chunk
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_sentences = min_sentences
        self.max_sentences = max_sentences

    def chunk(self, text: str, metadata: Dict[str, Any] = None) -> List[Chunk]:
        """Split text by sentences."""
        metadata = metadata or {}

        sentences = self._split_into_sentences(text)
        chunks = self._group_sentences(sentences)

        return [
            Chunk(
                content=chunk_text,
                index=i,
                start_char=text.find(chunk_text),
                end_char=text.find(chunk_text) + len(chunk_text),
                metadata={
                    **metadata,
                    "chunker": "sentence",
                    "sentence_count": len(chunk_text.split('. '))
                }
            )
            for i, chunk_text in enumerate(chunks)
        ]

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Basic sentence splitting
        sentences = self.SENTENCE_ENDINGS.split(text)

        # Clean up sentences
        cleaned = []
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                # Ensure sentence ends with punctuation
                if not sentence[-1] in '.!?':
                    sentence += '.'
                cleaned.append(sentence)

        return cleaned

    def _group_sentences(self, sentences: List[str]) -> List[str]:
        """Group sentences into chunks."""
        chunks = []
        current_chunk = []
        current_length = 0

        for sentence in sentences:
            sentence_length = len(sentence)

            # Check if adding this sentence exceeds limits
            would_exceed_size = current_length + sentence_length + 1 > self.chunk_size
            would_exceed_count = len(current_chunk) >= self.max_sentences

            if current_chunk and (would_exceed_size or would_exceed_count):
                # Save current chunk
                chunks.append(' '.join(current_chunk))

                # Keep overlap sentences
                overlap_sentences = current_chunk[-self.chunk_overlap:] if self.chunk_overlap > 0 else []
                current_chunk = overlap_sentences
                current_length = sum(len(s) + 1 for s in overlap_sentences)

            current_chunk.append(sentence)
            current_length += sentence_length + 1

        # Don't forget last chunk
        if current_chunk and len(current_chunk) >= self.min_sentences:
            chunks.append(' '.join(current_chunk))
        elif current_chunk:
            # Merge with previous chunk if too small
            if chunks:
                chunks[-1] += ' ' + ' '.join(current_chunk)
            else:
                chunks.append(' '.join(current_chunk))

        return chunks


class SlidingWindowChunker(BaseChunker):
    """
    Simple sliding window chunker.
    Creates overlapping chunks of fixed size.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        step_size: int = 800  # Overlap = chunk_size - step_size
    ):
        """
        Initialize sliding window chunker.

        Args:
            chunk_size: Size of each chunk
            step_size: Step between chunks (smaller = more overlap)
        """
        self.chunk_size = chunk_size
        self.step_size = step_size

    def chunk(self, text: str, metadata: Dict[str, Any] = None) -> List[Chunk]:
        """Create overlapping chunks using sliding window."""
        metadata = metadata or {}
        chunks = []

        start = 0
        index = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end]

            # Try to end at word boundary
            if end < len(text) and not text[end].isspace():
                last_space = chunk_text.rfind(' ')
                if last_space > self.chunk_size // 2:
                    chunk_text = chunk_text[:last_space]
                    end = start + last_space

            chunks.append(Chunk(
                content=chunk_text.strip(),
                index=index,
                start_char=start,
                end_char=end,
                metadata={
                    **metadata,
                    "chunker": "sliding_window"
                }
            ))

            start += self.step_size
            index += 1

        return chunks


class ChunkerFactory:
    """Factory for creating chunkers based on strategy name."""

    STRATEGIES = {
        'recursive': RecursiveChunker,
        'semantic': SemanticChunker,
        'sentence': SentenceChunker,
        'sliding_window': SlidingWindowChunker,
    }

    @classmethod
    def create(
        cls,
        strategy: str = 'semantic',
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        **kwargs
    ) -> BaseChunker:
        """
        Create a chunker instance.

        Args:
            strategy: Chunking strategy name
            chunk_size: Target chunk size
            chunk_overlap: Overlap between chunks
            **kwargs: Additional strategy-specific arguments

        Returns:
            Configured chunker instance
        """
        if strategy not in cls.STRATEGIES:
            raise ValueError(
                f"Unknown strategy: {strategy}. "
                f"Available: {list(cls.STRATEGIES.keys())}"
            )

        chunker_class = cls.STRATEGIES[strategy]

        # Build kwargs for chunker
        chunker_kwargs = {
            'chunk_size': chunk_size,
            'chunk_overlap': chunk_overlap,
            **kwargs
        }

        # Filter kwargs based on what the chunker accepts
        import inspect
        sig = inspect.signature(chunker_class.__init__)
        valid_params = set(sig.parameters.keys()) - {'self'}
        filtered_kwargs = {k: v for k, v in chunker_kwargs.items() if k in valid_params}

        return chunker_class(**filtered_kwargs)


def smart_chunk(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    strategy: str = 'semantic',
    metadata: Dict[str, Any] = None
) -> List[Chunk]:
    """
    Convenience function for chunking text with smart defaults.

    Args:
        text: Text to chunk
        chunk_size: Target chunk size
        chunk_overlap: Overlap between chunks
        strategy: Chunking strategy ('recursive', 'semantic', 'sentence', 'sliding_window')
        metadata: Additional metadata to attach to chunks

    Returns:
        List of Chunk objects
    """
    chunker = ChunkerFactory.create(
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return chunker.chunk(text, metadata)
