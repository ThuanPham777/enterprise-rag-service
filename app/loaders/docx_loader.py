"""
Microsoft Word (.docx) document loader with metadata extraction.
"""
from typing import List, Dict, Any
from datetime import datetime
from .base_loader import BaseLoader, LoadedDocument, DocumentMetadata

try:
    from docx import Document
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False


class DocxLoader(BaseLoader):
    """Loader for Microsoft Word documents (.docx)."""

    supported_extensions = ['.docx', '.doc']

    def __init__(self, extract_images: bool = False, use_vision: bool = False):
        """
        Initialize DOCX loader.

        Args:
            extract_images: Extract and process images from document
            use_vision: Use Vision API for image descriptions
        """
        if not DOCX_AVAILABLE:
            raise ImportError(
                "python-docx is required for Word documents. "
                "Install with: pip install python-docx"
            )
        self.extract_images = extract_images
        self.use_vision = use_vision

    def load(self, file_path: str) -> LoadedDocument:
        """Load a Word document and extract content with structure."""
        self.validate_file(file_path)

        doc = Document(file_path)
        metadata = self.extract_metadata(file_path)

        # Extract text content with structure awareness
        content_parts = []
        sections = []
        tables_data = []
        images_data = []
        current_section = None

        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue

            # Detect headings for section tracking
            if para.style.name.startswith('Heading'):
                heading_level = self._get_heading_level(para.style.name)
                current_section = {
                    "title": text,
                    "level": heading_level,
                    "start_index": len('\n'.join(content_parts))
                }
                sections.append(current_section)
                content_parts.append(f"\n{'#' * heading_level} {text}\n")
            else:
                content_parts.append(text)

        # Extract tables
        for i, table in enumerate(doc.tables):
            table_content = self._extract_table(table)
            tables_data.append({
                "index": i,
                "rows": len(table.rows),
                "cols": len(table.columns),
                "content": table_content
            })
            content_parts.append(f"\n[Table {i + 1}]\n{table_content}\n")

        # Extract images
        if self.extract_images:
            images_data = self._extract_images(doc, file_path)
            for i, img_data in enumerate(images_data):
                content_parts.append(f"\n[Image {i + 1}]\n{img_data['content']}\n")

        if images_data:
            metadata.extra['image_count'] = len(images_data)

        return LoadedDocument(
            content='\n'.join(content_parts),
            metadata=metadata,
            sections=sections,
            tables=tables_data
        )

    def _extract_images(self, doc, file_path: str) -> List[Dict[str, Any]]:
        """Extract and process images from DOCX."""
        images_data = []

        try:
            from app.core.image_processor import ImageProcessor
            from app.core.config import OPENAI_API_KEY

            processor = ImageProcessor(
                use_ocr=True,
                use_vision=self.use_vision,
                openai_api_key=OPENAI_API_KEY if self.use_vision else None,
            )

            # Get images from document relationships
            for rel in doc.part.rels.values():
                if "image" in rel.target_ref:
                    try:
                        image_data = rel.target_part.blob
                        content = processor.process_image_bytes(image_data, rel.target_ref)
                        if content:
                            images_data.append({
                                "name": rel.target_ref,
                                "content": content
                            })
                    except Exception as e:
                        pass  # Skip unprocessable images

        except Exception as e:
            pass  # Skip if image processing not available

        return images_data

    def extract_metadata(self, file_path: str) -> DocumentMetadata:
        """Extract metadata from Word document."""
        file_info = self.get_file_info(file_path)
        doc = Document(file_path)

        core_props = doc.core_properties

        return DocumentMetadata(
            file_name=file_info["file_name"],
            file_type=file_info["file_type"],
            file_size=file_info["file_size"],
            file_path=file_info["file_path"],
            title=core_props.title or None,
            author=core_props.author or None,
            subject=core_props.subject or None,
            keywords=self._parse_keywords(core_props.keywords),
            page_count=len(doc.paragraphs) // 50 + 1,  # Estimate
            extra={
                "created": core_props.created.isoformat() if core_props.created else None,
                "modified": core_props.modified.isoformat() if core_props.modified else None,
                "last_modified_by": core_props.last_modified_by,
                "revision": core_props.revision,
                "category": core_props.category,
            }
        )

    def _get_heading_level(self, style_name: str) -> int:
        """Extract heading level from style name."""
        try:
            return int(style_name.split()[-1])
        except (ValueError, IndexError):
            return 1

    def _extract_table(self, table) -> str:
        """Convert Word table to markdown-style text."""
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            rows.append(' | '.join(cells))
        return '\n'.join(rows)

    def _parse_keywords(self, keywords_str: str) -> List[str]:
        """Parse keywords string into list."""
        if not keywords_str:
            return []
        return [k.strip() for k in keywords_str.split(',') if k.strip()]
