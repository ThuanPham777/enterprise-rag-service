"""
HTML document loader with clean text extraction.
"""
from typing import List, Dict, Any
import re
from .base_loader import BaseLoader, LoadedDocument, DocumentMetadata

try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False


class HTMLLoader(BaseLoader):
    """Loader for HTML documents with structure preservation."""

    supported_extensions = ['.html', '.htm', '.xhtml']

    # Tags to skip content from
    SKIP_TAGS = {'script', 'style', 'meta', 'link', 'noscript', 'header',
                 'footer', 'nav', 'aside', 'iframe', 'svg'}

    # Tags that represent structural breaks
    BLOCK_TAGS = {'p', 'div', 'section', 'article', 'h1', 'h2', 'h3',
                  'h4', 'h5', 'h6', 'li', 'tr', 'br', 'hr'}

    def __init__(self,
                 remove_navigation: bool = True,
                 extract_links: bool = False,
                 extract_tables: bool = True):
        if not BS4_AVAILABLE:
            raise ImportError(
                "beautifulsoup4 is required for HTML files. "
                "Install with: pip install beautifulsoup4 lxml"
            )
        self.remove_navigation = remove_navigation
        self.extract_links = extract_links
        self.extract_tables = extract_tables

    def load(self, file_path: str) -> LoadedDocument:
        """Load HTML file and extract clean text content."""
        self.validate_file(file_path)

        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            html_content = f.read()

        soup = BeautifulSoup(html_content, 'lxml')
        metadata = self.extract_metadata(file_path)

        # Remove unwanted tags
        for tag in soup.find_all(self.SKIP_TAGS):
            tag.decompose()

        if self.remove_navigation:
            for tag in soup.find_all(['nav', 'header', 'footer', 'aside']):
                tag.decompose()

        # Extract structured content
        content_parts = []
        sections = []
        tables_data = []

        # Process headings and content
        main_content = soup.find('main') or soup.find('article') or soup.body or soup

        if main_content:
            content_parts, sections = self._extract_content_with_structure(main_content)

        # Extract tables if requested
        if self.extract_tables:
            for i, table in enumerate(soup.find_all('table')):
                table_content = self._extract_table(table)
                tables_data.append({
                    "index": i,
                    "content": table_content
                })

        # Update metadata with extracted title
        if soup.title and soup.title.string:
            metadata.title = soup.title.string.strip()

        return LoadedDocument(
            content='\n'.join(content_parts),
            metadata=metadata,
            sections=sections,
            tables=tables_data
        )

    def extract_metadata(self, file_path: str) -> DocumentMetadata:
        """Extract metadata from HTML file."""
        file_info = self.get_file_info(file_path)

        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            soup = BeautifulSoup(f.read(), 'lxml')

        # Extract meta tags
        title = None
        author = None
        description = None
        keywords = []
        language = None

        if soup.title:
            title = soup.title.string

        for meta in soup.find_all('meta'):
            name = meta.get('name', '').lower()
            content = meta.get('content', '')

            if name == 'author':
                author = content
            elif name == 'description':
                description = content
            elif name == 'keywords':
                keywords = [k.strip() for k in content.split(',')]

        # Get language from html tag
        html_tag = soup.find('html')
        if html_tag:
            language = html_tag.get('lang')

        return DocumentMetadata(
            file_name=file_info["file_name"],
            file_type=file_info["file_type"],
            file_size=file_info["file_size"],
            file_path=file_info["file_path"],
            title=title,
            author=author,
            subject=description,
            keywords=keywords,
            language=language
        )

    def _extract_content_with_structure(self, element) -> tuple:
        """Extract text content while preserving document structure."""
        content_parts = []
        sections = []

        for child in element.descendants:
            if child.name in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
                level = int(child.name[1])
                text = child.get_text(strip=True)
                if text:
                    sections.append({
                        "title": text,
                        "level": level,
                        "start_index": len('\n'.join(content_parts))
                    })
                    content_parts.append(f"\n{'#' * level} {text}\n")

            elif child.name == 'p':
                text = child.get_text(strip=True)
                if text:
                    content_parts.append(text + '\n')

            elif child.name == 'li':
                text = child.get_text(strip=True)
                if text:
                    content_parts.append(f"• {text}")

            elif child.name == 'code' or child.name == 'pre':
                text = child.get_text(strip=True)
                if text:
                    content_parts.append(f"\n```\n{text}\n```\n")

        # Fallback: if no structured content found, get all text
        if not content_parts:
            content_parts = [self._clean_text(element.get_text())]

        return content_parts, sections

    def _extract_table(self, table) -> str:
        """Convert HTML table to markdown format."""
        rows = []
        for row in table.find_all('tr'):
            cells = []
            for cell in row.find_all(['td', 'th']):
                cells.append(cell.get_text(strip=True))
            if cells:
                rows.append(' | '.join(cells))
        return '\n'.join(rows)

    def _clean_text(self, text: str) -> str:
        """Clean extracted text."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove excessive newlines
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()
