"""Image Processing Module.

Provides OCR and Vision API support for extracting text/descriptions from images.
"""
import base64
import logging
from typing import Optional
from pathlib import Path

logger = logging.getLogger(__name__)

# Check for PIL
try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

# Check for pytesseract (OCR)
try:
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

# Check for OpenAI (Vision API)
try:
    from openai import OpenAI
    VISION_AVAILABLE = True
except ImportError:
    VISION_AVAILABLE = False


class ImageProcessor:
    """Process images using OCR or Vision API."""

    def __init__(
        self,
        use_ocr: bool = True,
        use_vision: bool = False,
        ocr_language: str = "eng+vie",
        vision_model: str = "gpt-4o-mini",
        openai_api_key: str = None,
    ):
        """
        Initialize image processor.

        Args:
            use_ocr: Use OCR for text extraction (free, local)
            use_vision: Use Vision API for image description (paid, better quality)
            ocr_language: Tesseract language code (eng, vie, eng+vie)
            vision_model: OpenAI vision model (gpt-4o-mini, gpt-4o)
            openai_api_key: OpenAI API key for Vision API
        """
        self.use_ocr = use_ocr and OCR_AVAILABLE
        self.use_vision = use_vision and VISION_AVAILABLE
        self.ocr_language = ocr_language
        self.vision_model = vision_model

        if self.use_vision and openai_api_key:
            self.openai_client = OpenAI(api_key=openai_api_key)
        else:
            self.openai_client = None

    def process_image(self, image_path: str) -> Optional[str]:
        """
        Process an image and extract text/description.

        Args:
            image_path: Path to image file

        Returns:
            Extracted text or description, or None if failed
        """
        if not PIL_AVAILABLE:
            logger.warning("PIL not available. Install: pip install pillow")
            return None

        try:
            image = Image.open(image_path)

            # Try Vision API first (better quality)
            if self.use_vision and self.openai_client:
                result = self._process_with_vision(image_path)
                if result:
                    return result

            # Fallback to OCR
            if self.use_ocr:
                result = self._process_with_ocr(image)
                if result:
                    return result

            return None

        except Exception as e:
            logger.error(f"Image processing failed: {e}")
            return None

    def process_image_bytes(self, image_bytes: bytes, filename: str = "image") -> Optional[str]:
        """
        Process image from bytes.

        Args:
            image_bytes: Raw image bytes
            filename: Optional filename for logging

        Returns:
            Extracted text or description
        """
        if not PIL_AVAILABLE:
            return None

        try:
            from io import BytesIO
            image = Image.open(BytesIO(image_bytes))

            # Try Vision API first
            if self.use_vision and self.openai_client:
                result = self._process_bytes_with_vision(image_bytes)
                if result:
                    return result

            # Fallback to OCR
            if self.use_ocr:
                result = self._process_with_ocr(image)
                if result:
                    return result

            return None

        except Exception as e:
            logger.error(f"Image bytes processing failed for {filename}: {e}")
            return None

    def _process_with_ocr(self, image: "Image.Image") -> Optional[str]:
        """Extract text using OCR."""
        if not OCR_AVAILABLE:
            logger.warning("pytesseract not available. Install: pip install pytesseract")
            return None

        try:
            text = pytesseract.image_to_string(image, lang=self.ocr_language)
            text = text.strip()

            if text:
                return f"[OCR Text]: {text}"
            return None

        except Exception as e:
            logger.error(f"OCR failed: {e}")
            return None

    def _process_with_vision(self, image_path: str) -> Optional[str]:
        """Describe image using Vision API."""
        if not self.openai_client:
            return None

        try:
            # Read and encode image
            with open(image_path, "rb") as f:
                image_data = base64.b64encode(f.read()).decode("utf-8")

            # Detect image type
            ext = Path(image_path).suffix.lower()
            media_type = {
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".png": "image/png",
                ".gif": "image/gif",
                ".webp": "image/webp",
            }.get(ext, "image/jpeg")

            return self._call_vision_api(image_data, media_type)

        except Exception as e:
            logger.error(f"Vision API failed: {e}")
            return None

    def _process_bytes_with_vision(self, image_bytes: bytes) -> Optional[str]:
        """Describe image bytes using Vision API."""
        if not self.openai_client:
            return None

        try:
            image_data = base64.b64encode(image_bytes).decode("utf-8")
            return self._call_vision_api(image_data, "image/jpeg")

        except Exception as e:
            logger.error(f"Vision API failed: {e}")
            return None

    def _call_vision_api(self, image_data: str, media_type: str) -> Optional[str]:
        """Call OpenAI Vision API."""
        try:
            response = self.openai_client.chat.completions.create(
                model=self.vision_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Mô tả chi tiết nội dung hình ảnh này bằng tiếng Việt. "
                                        "Nếu có text/bảng/biểu đồ, hãy trích xuất nội dung. "
                                        "Trả lời ngắn gọn, tập trung vào thông tin quan trọng.",
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{media_type};base64,{image_data}",
                                    "detail": "auto",
                                },
                            },
                        ],
                    }
                ],
                max_tokens=500,
            )

            description = response.choices[0].message.content.strip()
            if description:
                return f"[Image Description]: {description}"
            return None

        except Exception as e:
            logger.error(f"Vision API call failed: {e}")
            return None


# Singleton instance (lazy init)
_image_processor: Optional[ImageProcessor] = None


def get_image_processor(
    use_ocr: bool = True,
    use_vision: bool = False,
    openai_api_key: str = None,
) -> ImageProcessor:
    """Get or create image processor instance."""
    global _image_processor

    if _image_processor is None:
        _image_processor = ImageProcessor(
            use_ocr=use_ocr,
            use_vision=use_vision,
            openai_api_key=openai_api_key,
        )

    return _image_processor
