"""
PowerPoint (.pptx) document loader with slide-by-slide extraction.
Supports image extraction with OCR or Vision API.
"""
import io
from typing import List, Dict, Any
from .base_loader import BaseLoader, LoadedDocument, DocumentMetadata

try:
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    PPTX_AVAILABLE = True
except ImportError:
    PPTX_AVAILABLE = False


class PowerPointLoader(BaseLoader):
    """Loader for PowerPoint presentations (.pptx)."""

    supported_extensions = ['.pptx', '.ppt']

    def __init__(
        self,
        include_notes: bool = True,
        include_tables: bool = True,
        extract_images: bool = False,
        use_vision: bool = False
    ):
        if not PPTX_AVAILABLE:
            raise ImportError(
                "python-pptx is required for PowerPoint files. "
                "Install with: pip install python-pptx"
            )
        self.include_notes = include_notes
        self.include_tables = include_tables
        self.extract_images = extract_images
        self.use_vision = use_vision

    def load(self, file_path: str) -> LoadedDocument:
        """Load PowerPoint file and extract content from all slides."""
        self.validate_file(file_path)

        prs = Presentation(file_path)
        metadata = self.extract_metadata(file_path)

        content_parts = []
        sections = []
        tables_data = []
        images_data = []

        for slide_num, slide in enumerate(prs.slides, 1):
            slide_content = self._extract_slide_content(slide, slide_num)

            # Add slide header as section
            sections.append({
                "title": f"Slide {slide_num}",
                "level": 1,
                "start_index": len('\n'.join(content_parts))
            })

            content_parts.append(f"\n## Slide {slide_num}\n")
            content_parts.extend(slide_content["text_parts"])

            # Extract notes if requested
            if self.include_notes and slide.has_notes_slide:
                notes_text = slide.notes_slide.notes_text_frame.text.strip()
                if notes_text:
                    content_parts.append(f"\n**Notes:** {notes_text}\n")

            # Collect table data
            if slide_content["tables"]:
                tables_data.extend(slide_content["tables"])

            # Extract images if requested
            if self.extract_images:
                slide_images = self._extract_images(slide, slide_num)
                if slide_images:
                    images_data.extend(slide_images)
                    # Add image descriptions to content
                    for img in slide_images:
                        if img.get("description"):
                            content_parts.append(f"\n**[Image]:** {img['description']}\n")

        metadata.page_count = len(prs.slides)

        return LoadedDocument(
            content='\n'.join(content_parts),
            metadata=metadata,
            sections=sections,
            tables=tables_data,
            images=images_data
        )

    def extract_metadata(self, file_path: str) -> DocumentMetadata:
        """Extract metadata from PowerPoint file."""
        file_info = self.get_file_info(file_path)
        prs = Presentation(file_path)

        core_props = prs.core_properties

        return DocumentMetadata(
            file_name=file_info["file_name"],
            file_type=file_info["file_type"],
            file_size=file_info["file_size"],
            file_path=file_info["file_path"],
            title=core_props.title or None,
            author=core_props.author or None,
            subject=core_props.subject or None,
            keywords=self._parse_keywords(core_props.keywords),
            page_count=len(prs.slides),
            extra={
                "created": core_props.created.isoformat() if core_props.created else None,
                "modified": core_props.modified.isoformat() if core_props.modified else None,
                "last_modified_by": core_props.last_modified_by,
                "revision": core_props.revision,
                "category": core_props.category,
            }
        )

    def _extract_slide_content(self, slide, slide_num: int) -> Dict[str, Any]:
        """Extract content from a single slide."""
        text_parts = []
        tables = []

        for shape in slide.shapes:
            # Extract text from text frames
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    text = paragraph.text.strip()
                    if text:
                        # Check if it's a title
                        if shape == slide.shapes.title:
                            text_parts.append(f"### {text}")
                        else:
                            # Detect bullet points
                            if paragraph.level > 0:
                                indent = "  " * paragraph.level
                                text_parts.append(f"{indent}• {text}")
                            else:
                                text_parts.append(text)

            # Extract tables
            if self.include_tables and shape.has_table:
                table = shape.table
                table_content = self._extract_table(table)
                tables.append({
                    "slide": slide_num,
                    "rows": len(table.rows),
                    "cols": len(table.columns),
                    "content": table_content
                })
                text_parts.append(f"\n{table_content}\n")

        return {
            "text_parts": text_parts,
            "tables": tables
        }

    def _extract_table(self, table) -> str:
        """Convert PowerPoint table to markdown format."""
        rows = []
        for row_idx, row in enumerate(table.rows):
            cells = []
            for cell in row.cells:
                cells.append(cell.text.strip())
            rows.append(' | '.join(cells))

            # Add header separator after first row
            if row_idx == 0:
                rows.append(' | '.join(['---'] * len(table.columns)))

        return '\n'.join(rows)

    def _parse_keywords(self, keywords_str: str) -> List[str]:
        """Parse keywords string into list."""
        if not keywords_str:
            return []
        return [k.strip() for k in keywords_str.split(',') if k.strip()]

    def _extract_images(self, slide, slide_num: int) -> List[Dict[str, Any]]:
        """Extract images from a slide and process them."""
        images = []
        img_count = 0

        for shape in slide.shapes:
            # Check for picture shapes
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                try:
                    image_blob = shape.image.blob
                    img_count += 1

                    image_info = {
                        "slide": slide_num,
                        "index": img_count,
                        "content_type": shape.image.content_type,
                        "description": None
                    }

                    # Process image to extract text/description
                    description = self._process_image_bytes(image_blob)
                    if description:
                        image_info["description"] = description

                    images.append(image_info)
                except Exception as e:
                    print(f"Warning: Could not extract image from slide {slide_num}: {e}")

        return images

    def _process_image_bytes(self, image_bytes: bytes) -> str:
        """Process image bytes using OCR or Vision API."""
        try:
            from ..core.image_processor import get_image_processor

            processor = get_image_processor()
            return processor.process_image_bytes(image_bytes, use_vision=self.use_vision)
        except Exception as e:
            print(f"Warning: Image processing failed: {e}")
            return None
