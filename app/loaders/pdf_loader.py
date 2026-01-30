"""
Enhanced PDF loader with OCR support and table extraction.
"""
from typing import List, Dict, Any, Optional
from pathlib import Path
import re
import logging

from .base_loader import BaseLoader, LoadedDocument, DocumentMetadata

try:
    from pypdf import PdfReader
    PYPDF_AVAILABLE = True
except ImportError:
    PYPDF_AVAILABLE = False

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False

try:
    import pytesseract
    from pdf2image import convert_from_path
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

logger = logging.getLogger(__name__)


class PDFLoader(BaseLoader):
    """
    Enhanced PDF loader with multiple extraction strategies:
    1. pypdf for basic text extraction
    2. pdfplumber for table-aware extraction
    3. OCR (pytesseract) for scanned documents
    """

    supported_extensions = ['.pdf']

    def __init__(self,
                 use_ocr: bool = False,
                 extract_tables: bool = True,
                 extract_images: bool = False,
                 use_vision: bool = False,
                 ocr_language: str = 'eng+vie'):
        """
        Initialize PDF loader.

        Args:
            use_ocr: Enable OCR for scanned documents
            extract_tables: Extract tables as structured data
            extract_images: Extract and process images from PDF
            use_vision: Use Vision API for image descriptions (requires OpenAI API key)
            ocr_language: Language for OCR (default: English + Vietnamese)
        """
        if not PYPDF_AVAILABLE:
            raise ImportError("pypdf is required. Install with: pip install pypdf")

        self.use_ocr = use_ocr
        self.extract_tables = extract_tables and PDFPLUMBER_AVAILABLE
        self.extract_images = extract_images
        self.use_vision = use_vision
        self.ocr_language = ocr_language

    def load(self, file_path: str) -> LoadedDocument:
        """Load PDF with smart extraction strategy."""
        self.validate_file(file_path)

        metadata = self.extract_metadata(file_path)

        # Try pdfplumber first for better extraction
        if PDFPLUMBER_AVAILABLE:
            content, tables, sections, images = self._extract_with_pdfplumber(file_path)
        else:
            content, tables, sections, images = self._extract_with_pypdf(file_path)

        # Check if OCR is needed (very little text extracted)
        if self.use_ocr and len(content.strip()) < 100:
            logger.info(f"Low text content detected, attempting OCR for {file_path}")
            ocr_content = self._extract_with_ocr(file_path)
            if ocr_content and len(ocr_content) > len(content):
                content = ocr_content
                metadata.extra['extraction_method'] = 'ocr'

        # Add image count to metadata
        if images:
            metadata.extra['image_count'] = len(images)

        return LoadedDocument(
            content=content,
            metadata=metadata,
            sections=sections,
            tables=tables
        )

    def extract_metadata(self, file_path: str) -> DocumentMetadata:
        """Extract comprehensive metadata from PDF."""
        file_info = self.get_file_info(file_path)
        reader = PdfReader(file_path)

        pdf_metadata = reader.metadata or {}

        # Extract title - try multiple fields
        title = None
        for key in ['/Title', 'title', '/Subject']:
            if key in pdf_metadata and pdf_metadata[key]:
                title = str(pdf_metadata[key])
                break

        # Extract author
        author = None
        for key in ['/Author', 'author', '/Creator']:
            if key in pdf_metadata and pdf_metadata[key]:
                author = str(pdf_metadata[key])
                break

        # Extract keywords
        keywords = []
        if '/Keywords' in pdf_metadata and pdf_metadata['/Keywords']:
            keywords = [k.strip() for k in str(pdf_metadata['/Keywords']).split(',')]

        return DocumentMetadata(
            file_name=file_info["file_name"],
            file_type=file_info["file_type"],
            file_size=file_info["file_size"],
            file_path=file_info["file_path"],
            page_count=len(reader.pages),
            title=title,
            author=author,
            keywords=keywords,
            extra={
                "producer": str(pdf_metadata.get('/Producer', '')),
                "creator": str(pdf_metadata.get('/Creator', '')),
                "creation_date": str(pdf_metadata.get('/CreationDate', '')),
                "modification_date": str(pdf_metadata.get('/ModDate', '')),
                "is_encrypted": reader.is_encrypted,
                "extraction_method": 'pdfplumber' if PDFPLUMBER_AVAILABLE else 'pypdf'
            }
        )

    def _extract_with_pdfplumber(self, file_path: str) -> tuple:
        """Extract text and tables using pdfplumber."""
        import pdfplumber

        content_parts = []
        tables_data = []
        sections = []
        images_data = []

        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                # Extract text
                text = page.extract_text() or ""

                if text.strip():
                    # Add page marker
                    content_parts.append(f"\n--- Page {page_num} ---\n")
                    content_parts.append(text)

                    # Detect headers for sections
                    page_sections = self._detect_headers(text, len('\n'.join(content_parts)))
                    sections.extend(page_sections)

                # Extract tables
                if self.extract_tables:
                    tables = page.extract_tables()
                    for table_idx, table in enumerate(tables):
                        if table:
                            table_content = self._format_table(table)
                            tables_data.append({
                                "page": page_num,
                                "index": table_idx,
                                "content": table_content,
                                "rows": len(table),
                                "cols": len(table[0]) if table else 0
                            })
                            content_parts.append(f"\n[Table {len(tables_data)}]\n{table_content}\n")

                # Extract images
                if self.extract_images:
                    images = page.images
                    for img_idx, img in enumerate(images):
                        image_content = self._process_image(page, img, page_num, img_idx)
                        if image_content:
                            images_data.append({
                                "page": page_num,
                                "index": img_idx,
                                "content": image_content
                            })
                            content_parts.append(f"\n[Image {len(images_data)} - Page {page_num}]\n{image_content}\n")

        return '\n'.join(content_parts), tables_data, sections, images_data

    def _extract_with_pypdf(self, file_path: str) -> tuple:
        """Basic extraction using pypdf."""
        reader = PdfReader(file_path)

        content_parts = []
        sections = []
        images_data = []

        for page_num, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""

            if text.strip():
                content_parts.append(f"\n--- Page {page_num} ---\n")
                content_parts.append(text)

                # Detect headers
                page_sections = self._detect_headers(text, len('\n'.join(content_parts)))
                sections.extend(page_sections)

            # Extract images from pypdf
            if self.extract_images:
                images = self._extract_images_pypdf(page, page_num)
                for img_data in images:
                    images_data.append(img_data)
                    content_parts.append(f"\n[Image {len(images_data)} - Page {page_num}]\n{img_data['content']}\n")

        return '\n'.join(content_parts), [], sections, images_data

    def _extract_images_pypdf(self, page, page_num: int) -> list:
        """Extract and process images from pypdf page."""
        images_data = []

        try:
            if '/XObject' not in page['/Resources']:
                return images_data

            xobject = page['/Resources']['/XObject'].get_object()

            for obj_name in xobject:
                obj = xobject[obj_name]
                if obj['/Subtype'] == '/Image':
                    try:
                        # Get image data
                        image_bytes = obj.get_data()
                        image_content = self._process_image_bytes(image_bytes, page_num, len(images_data))

                        if image_content:
                            images_data.append({
                                "page": page_num,
                                "index": len(images_data),
                                "content": image_content
                            })
                    except Exception as e:
                        logger.debug(f"Could not extract image from page {page_num}: {e}")

        except Exception as e:
            logger.debug(f"No images found on page {page_num}: {e}")

        return images_data
        sections = []

        for page_num, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""

            if text.strip():
                content_parts.append(f"\n--- Page {page_num} ---\n")
                content_parts.append(text)

                # Detect headers
                page_sections = self._detect_headers(text, len('\n'.join(content_parts)))
                sections.extend(page_sections)

        return '\n'.join(content_parts), [], sections

    def _extract_with_ocr(self, file_path: str) -> Optional[str]:
        """Extract text using OCR for scanned documents."""
        if not OCR_AVAILABLE:
            logger.warning("OCR not available. Install pytesseract and pdf2image.")
            return None

        try:
            images = convert_from_path(file_path)
            text_parts = []

            for i, image in enumerate(images, 1):
                text = pytesseract.image_to_string(image, lang=self.ocr_language)
                if text.strip():
                    text_parts.append(f"\n--- Page {i} (OCR) ---\n")
                    text_parts.append(text)

            return '\n'.join(text_parts)
        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
            return None

    def _detect_headers(self, text: str, offset: int = 0) -> List[Dict[str, Any]]:
        """Detect potential section headers in text."""
        sections = []

        # Pattern for numbered sections (e.g., "1. Introduction", "2.1 Methods")
        numbered_pattern = r'^(\d+\.?\d*\.?\d*)\s+([A-Z][^\n]{2,50})$'

        # Pattern for all-caps headers
        caps_pattern = r'^([A-Z][A-Z\s]{2,40})$'

        for line in text.split('\n'):
            line = line.strip()

            # Check numbered sections
            match = re.match(numbered_pattern, line, re.MULTILINE)
            if match:
                sections.append({
                    "title": match.group(2).strip(),
                    "level": len(match.group(1).split('.')),
                    "start_index": offset + text.find(line)
                })
                continue

            # Check all-caps headers
            if len(line) > 3 and line.isupper() and len(line) < 50:
                sections.append({
                    "title": line.title(),
                    "level": 1,
                    "start_index": offset + text.find(line)
                })

        return sections

    def _format_table(self, table: List[List]) -> str:
        """Format table data as markdown."""
        if not table:
            return ""

        rows = []
        for row_idx, row in enumerate(table):
            # Clean cells
            cells = [str(cell).strip() if cell else "" for cell in row]
            rows.append(' | '.join(cells))

            # Add header separator after first row
            if row_idx == 0:
                rows.append(' | '.join(['---'] * len(cells)))

        return '\n'.join(rows)

    def _process_image(self, page, img: dict, page_num: int, img_idx: int) -> Optional[str]:
        """Process image from pdfplumber page."""
        try:
            # Get image bbox and crop from page
            x0, y0, x1, y1 = img['x0'], img['top'], img['x1'], img['bottom']
            cropped = page.within_bbox((x0, y0, x1, y1))

            # Convert to PIL image
            pil_image = cropped.to_image(resolution=150).original

            # Process with ImageProcessor
            from app.core.image_processor import ImageProcessor
            from app.core.config import OPENAI_API_KEY

            processor = ImageProcessor(
                use_ocr=self.use_ocr,
                use_vision=self.use_vision,
                ocr_language=self.ocr_language,
                openai_api_key=OPENAI_API_KEY if self.use_vision else None,
            )

            # Save to bytes and process
            from io import BytesIO
            buffer = BytesIO()
            pil_image.save(buffer, format='PNG')
            image_bytes = buffer.getvalue()

            return processor.process_image_bytes(image_bytes, f"page{page_num}_img{img_idx}")

        except Exception as e:
            logger.debug(f"Could not process image on page {page_num}: {e}")
            return None

    def _process_image_bytes(self, image_bytes: bytes, page_num: int, img_idx: int) -> Optional[str]:
        """Process image bytes."""
        try:
            from app.core.image_processor import ImageProcessor
            from app.core.config import OPENAI_API_KEY

            processor = ImageProcessor(
                use_ocr=self.use_ocr,
                use_vision=self.use_vision,
                ocr_language=self.ocr_language,
                openai_api_key=OPENAI_API_KEY if self.use_vision else None,
            )

            return processor.process_image_bytes(image_bytes, f"page{page_num}_img{img_idx}")

        except Exception as e:
            logger.debug(f"Could not process image bytes: {e}")
            return None


# Backward compatibility function
def load_pdf(path: str) -> str:
    """Legacy function for backward compatibility."""
    loader = PDFLoader()
    doc = loader.load(path)
    return doc.content
