"""
Plain text and code file loader with language detection.
"""
from typing import List, Dict, Any, Optional
from pathlib import Path
import re
from .base_loader import BaseLoader, LoadedDocument, DocumentMetadata


class TextLoader(BaseLoader):
    """Loader for plain text files (.txt, .log, .text)."""

    supported_extensions = ['.txt', '.text', '.log', '.md', '.rst', '.json', '.xml', '.yaml', '.yml']

    # Code file extensions with their languages
    CODE_EXTENSIONS = {
        '.py': 'python',
        '.js': 'javascript',
        '.ts': 'typescript',
        '.jsx': 'javascript',
        '.tsx': 'typescript',
        '.java': 'java',
        '.cpp': 'cpp',
        '.c': 'c',
        '.h': 'c',
        '.hpp': 'cpp',
        '.cs': 'csharp',
        '.go': 'go',
        '.rs': 'rust',
        '.rb': 'ruby',
        '.php': 'php',
        '.swift': 'swift',
        '.kt': 'kotlin',
        '.scala': 'scala',
        '.sql': 'sql',
        '.sh': 'bash',
        '.bash': 'bash',
        '.zsh': 'zsh',
        '.ps1': 'powershell',
        '.r': 'r',
        '.R': 'r',
    }

    def __init__(self, encoding: str = 'utf-8', detect_encoding: bool = True):
        self.encoding = encoding
        self.detect_encoding = detect_encoding

    def load(self, file_path: str) -> LoadedDocument:
        """Load a text file."""
        self.validate_file(file_path)

        content = self._read_file_content(file_path)
        metadata = self.extract_metadata(file_path)

        # Detect sections based on content patterns
        sections = self._detect_sections(content)

        return LoadedDocument(
            content=content,
            metadata=metadata,
            sections=sections
        )

    def extract_metadata(self, file_path: str) -> DocumentMetadata:
        """Extract metadata from text file."""
        file_info = self.get_file_info(file_path)
        path = Path(file_path)

        content = self._read_file_content(file_path)

        # Detect language for code files
        language = self.CODE_EXTENSIONS.get(path.suffix.lower())

        # Count lines
        line_count = content.count('\n') + 1

        return DocumentMetadata(
            file_name=file_info["file_name"],
            file_type=file_info["file_type"],
            file_size=file_info["file_size"],
            file_path=file_info["file_path"],
            language=language,
            extra={
                "line_count": line_count,
                "encoding": self.encoding,
                "is_code_file": language is not None
            }
        )

    def _read_file_content(self, file_path: str) -> str:
        """Read file content with encoding detection."""
        encodings = [self.encoding, 'utf-8', 'latin-1', 'cp1252', 'iso-8859-1']

        for enc in encodings:
            try:
                with open(file_path, 'r', encoding=enc) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue

        # Fallback: read with errors ignored
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()

    def _detect_sections(self, content: str) -> List[Dict[str, Any]]:
        """Detect section headers in text content."""
        sections = []

        # Markdown-style headers
        md_pattern = r'^(#{1,6})\s+(.+)$'
        for match in re.finditer(md_pattern, content, re.MULTILINE):
            level = len(match.group(1))
            title = match.group(2).strip()
            sections.append({
                "title": title,
                "level": level,
                "start_index": match.start()
            })

        # RST-style headers (underlined)
        rst_pattern = r'^(.+)\n([=\-~^]+)$'
        for match in re.finditer(rst_pattern, content, re.MULTILINE):
            title = match.group(1).strip()
            underline = match.group(2)[0]
            level_map = {'=': 1, '-': 2, '~': 3, '^': 4}
            level = level_map.get(underline, 2)
            sections.append({
                "title": title,
                "level": level,
                "start_index": match.start()
            })

        return sections

    def validate_file(self, file_path: str) -> bool:
        """Validate text file - more permissive than base class."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        return True


class MarkdownLoader(TextLoader):
    """Specialized loader for Markdown files with better structure extraction."""

    supported_extensions = ['.md', '.markdown', '.mdown', '.mkd']

    def load(self, file_path: str) -> LoadedDocument:
        """Load Markdown file with enhanced structure detection."""
        self.validate_file(file_path)

        content = self._read_file_content(file_path)
        metadata = self.extract_metadata(file_path)

        # Extract structure
        sections = self._extract_md_sections(content)
        tables = self._extract_md_tables(content)

        # Extract front matter if present (YAML)
        front_matter, content_without_fm = self._extract_front_matter(content)
        if front_matter:
            metadata.extra['front_matter'] = front_matter

        # Extract code blocks
        code_blocks = self._extract_code_blocks(content)
        if code_blocks:
            metadata.extra['code_blocks'] = len(code_blocks)

        return LoadedDocument(
            content=content_without_fm if front_matter else content,
            metadata=metadata,
            sections=sections,
            tables=tables
        )

    def _extract_md_sections(self, content: str) -> List[Dict[str, Any]]:
        """Extract markdown section headers."""
        sections = []
        pattern = r'^(#{1,6})\s+(.+)$'

        for match in re.finditer(pattern, content, re.MULTILINE):
            level = len(match.group(1))
            title = match.group(2).strip()
            sections.append({
                "title": title,
                "level": level,
                "start_index": match.start()
            })

        return sections

    def _extract_md_tables(self, content: str) -> List[Dict[str, Any]]:
        """Extract markdown tables."""
        tables = []
        # Simple pattern for markdown tables
        table_pattern = r'(\|.+\|[\r\n]+)+\|[\s\-:]+\|[\r\n]+(\|.+\|[\r\n]+)+'

        for i, match in enumerate(re.finditer(table_pattern, content)):
            tables.append({
                "index": i,
                "content": match.group(0),
                "start_index": match.start()
            })

        return tables

    def _extract_front_matter(self, content: str) -> tuple:
        """Extract YAML front matter from markdown."""
        if not content.startswith('---'):
            return None, content

        end_match = content.find('---', 3)
        if end_match == -1:
            return None, content

        front_matter = content[3:end_match].strip()
        content_without_fm = content[end_match + 3:].strip()

        # Try to parse as YAML
        try:
            import yaml
            parsed = yaml.safe_load(front_matter)
            return parsed, content_without_fm
        except:
            return front_matter, content_without_fm

    def _extract_code_blocks(self, content: str) -> List[Dict[str, Any]]:
        """Extract fenced code blocks."""
        blocks = []
        pattern = r'```(\w*)\n(.*?)```'

        for match in re.finditer(pattern, content, re.DOTALL):
            language = match.group(1) or 'unknown'
            code = match.group(2)
            blocks.append({
                "language": language,
                "code": code,
                "start_index": match.start()
            })

        return blocks
