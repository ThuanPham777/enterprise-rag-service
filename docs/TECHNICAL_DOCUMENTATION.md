# Enterprise RAG Service - Technical Documentation

## Mục lục

1. [Tổng quan Pipeline](#1-tổng-quan-pipeline)
2. [Document Loaders - Phân tích file](#2-document-loaders---phân-tích-file)
3. [Xử lý nội dung đặc biệt: Table & Image](#3-xử-lý-nội-dung-đặc-biệt-table--image)
4. [Text Preprocessing](#4-text-preprocessing)
5. [Chunking Strategies](#5-chunking-strategies)
6. [Embedding](#6-embedding)
7. [Retrieval & Access Control](#7-retrieval--access-control)
8. [Answer Generation](#8-answer-generation)
9. [Quyết định kỹ thuật quan trọng](#9-quyết-định-kỹ-thuật-quan-trọng)

---

## 1. Tổng quan Pipeline

```
┌─────────────┐    ┌──────────────┐    ┌───────────┐    ┌──────────┐    ┌─────────┐
│  Document   │───▶│   Loader     │───▶│ Preprocess│───▶│ Chunking │───▶│Embedding│
│ (PDF, DOCX) │    │ (Parse file) │    │ (Clean)   │    │ (Split)  │    │(Vectors)│
└─────────────┘    └──────────────┘    └───────────┘    └──────────┘    └────┬────┘
                                                                              │
                                                                              ▼
┌─────────────┐    ┌──────────────┐    ┌───────────┐    ┌──────────┐    ┌─────────┐
│   Answer    │◀───│     LLM      │◀───│  Context  │◀───│ Retrieve │◀───│ Qdrant  │
│             │    │ (Generate)   │    │ (Top-K)   │    │ (Search) │    │ (Store) │
└─────────────┘    └──────────────┘    └───────────┘    └──────────┘    └─────────┘
```

### Ingestion Flow

```
POST /api/v1/ingest
    ↓
1. Validate file exists
2. Load document → extract text + metadata
3. Preprocess → clean text
4. Chunk → split into segments
5. Embed → convert to vectors
6. Store → save to Qdrant with access control metadata
```

### Query Flow

```
POST /api/v1/query
    ↓
1. Embed query → vector
2. Search Qdrant with access filters
3. Retrieve top-K chunks
4. Send to LLM with context
5. Return answer + sources
```

---

## 2. Document Loaders - Phân tích file

### Supported Formats

| Format       | Library                | Capabilities                 |
| ------------ | ---------------------- | ---------------------------- |
| **PDF**      | `pdfplumber` + `pypdf` | Text, tables, OCR (optional) |
| **DOCX**     | `python-docx`          | Text, headings, tables       |
| **XLSX/CSV** | `openpyxl`             | Sheets → markdown tables     |
| **PPTX**     | `python-pptx`          | Slides, notes, tables        |
| **HTML**     | `beautifulsoup4`       | Clean text extraction        |
| **Markdown** | Built-in               | Preserve structure           |
| **TXT**      | Built-in               | Plain text                   |

### Loader Architecture

```python
# Base class cho tất cả loaders
class BaseLoader(ABC):
    def load(file_path) -> LoadedDocument
    def extract_metadata(file_path) -> DocumentMetadata
    def validate_file(file_path)

# LoadedDocument structure
@dataclass
class LoadedDocument:
    content: str           # Full text content
    metadata: DocumentMetadata
    sections: List[dict]   # Detected sections/headers
    tables: List[dict]     # Extracted tables
```

### PDF Loader - Chi tiết

```python
# Chiến lược extraction theo thứ tự ưu tiên:
1. pdfplumber (preferred) - Better table handling
2. pypdf (fallback) - Basic text extraction
3. OCR via pytesseract (optional) - For scanned documents

# Khi nào dùng OCR:
if len(extracted_text) < 100 characters:
    trigger_ocr()
```

---

## 3. Xử lý nội dung đặc biệt: Table & Image

### 3.1 Table Handling

#### Cách xử lý hiện tại:

**PDF Tables (pdfplumber):**

```python
# Extract tables từ mỗi page
tables = page.extract_tables()

# Convert to Markdown format
for table in tables:
    markdown = format_as_markdown_table(table)
    content += f"\n[Table {index}]\n{markdown}\n"
```

**Ví dụ output:**

```markdown
[Table 1]
Name | Department | Salary
--- | --- | ---
John | Engineering | 5000
Jane | HR | 4500
```

**DOCX Tables:**

```python
for table in doc.tables:
    rows = []
    for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells]
        rows.append(' | '.join(cells))
    content += '\n'.join(rows)
```

**Excel:**

```python
# Mỗi sheet được convert thành markdown table
# Header row → table header
# Remaining rows → table body
```

**PowerPoint:**

```python
if shape.has_table:
    table_content = extract_table(shape.table)
    # Same markdown format
```

#### Ưu điểm của cách tiếp cận hiện tại:

- ✅ Tables được preserve structure dưới dạng text
- ✅ LLM có thể "đọc" và hiểu table content
- ✅ Searchable qua semantic search
- ✅ Không cần model riêng cho table understanding

#### Hạn chế:

- ⚠️ Complex tables (merged cells) có thể bị mất structure
- ⚠️ Very large tables có thể bị split giữa chunks
- ⚠️ Không có table-specific embedding

### 3.2 Image Handling

#### Cách xử lý hiện tại:

**✅ Images được xử lý thông qua 2 phương thức:**

```python
# Có thể bật trong config:
EXTRACT_IMAGES=true     # Bật tính năng extract images
USE_VISION_API=false    # false = OCR, true = Vision API
```

#### Option 1: OCR (pytesseract) - Free, Local

```python
# Dùng pytesseract để trích xuất text từ images
# Tốt cho: diagrams, screenshots với text, scanned docs

from PIL import Image
import pytesseract

text = pytesseract.image_to_string(
    image,
    lang='eng+vie'  # Configurable via OCR_LANGUAGE
)
```

**Cài đặt OCR:**

```bash
# Windows: Download từ https://github.com/UB-Mannheim/tesseract/wiki
# Linux: sudo apt install tesseract-ocr tesseract-ocr-vie
# Mac: brew install tesseract tesseract-lang
pip install pytesseract
```

#### Option 2: Vision API (GPT-4o-mini) - Better Quality

```python
# Dùng OpenAI Vision API để mô tả images
# Tốt cho: photos, complex diagrams, charts

# Gửi image (base64) → Vision model → Text description
response = openai.chat.completions.create(
    model="gpt-4o-mini",  # Configurable via VISION_MODEL
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this image..."},
            {"type": "image_url", "image_url": {"url": f"data:image/...;base64,{b64}"}}
        ]
    }]
)
```

#### Loaders có hỗ trợ Image:

| Loader   | Method                    | Usage                                              |
| -------- | ------------------------- | -------------------------------------------------- |
| **PDF**  | `_extract_images_pypdf()` | `PDFLoader(extract_images=True, use_vision=False)` |
| **DOCX** | `_extract_images()`       | `DocxLoader(extract_images=True, use_vision=True)` |
| **PPTX** | `_extract_images()`       | `PowerPointLoader(extract_images=True)`            |

#### Image Processing Module:

```python
# app/core/image_processor.py
class ImageProcessor:
    def process_image(self, image_path: str, use_vision: bool = False) -> str
    def process_image_bytes(self, image_bytes: bytes, use_vision: bool = False) -> str

# Singleton pattern
processor = get_image_processor()
```

#### Output trong LoadedDocument:

```python
@dataclass
class LoadedDocument:
    content: str           # Text + [Image]: descriptions
    metadata: DocumentMetadata
    sections: List[dict]
    tables: List[dict]
    images: List[dict]     # NEW: Image metadata + descriptions
```

**Ví dụ content với images:**

```markdown
## Slide 1

### Company Overview

**[Image]:** A bar chart showing revenue growth from 2020 to 2024,
with values increasing from $10M to $50M...

## Slide 2

...
```

#### Ưu điểm:

- ✅ Images được convert thành searchable text
- ✅ Có thể tìm kiếm nội dung trong hình ảnh
- ✅ LLM có context đầy đủ từ cả text và images
- ✅ Flexible: chọn OCR (free) hoặc Vision API (quality)

#### Hạn chế:

- ⚠️ OCR chất lượng phụ thuộc vào image resolution
- ⚠️ Vision API có chi phí (~$0.001-0.002/image với gpt-4o-mini)
- ⚠️ Processing time tăng khi có nhiều images

### 3.3 Recommendation cho Table & Image

| Content Type    | Status         | Recommendation                         |
| --------------- | -------------- | -------------------------------------- |
| Simple tables   | ✅ Good        | Keep as-is                             |
| Complex tables  | ⚠️ Partial     | Consider table-specific chunking       |
| Charts/Diagrams | ✅ Supported   | Use `extract_images=True` + Vision API |
| Photos          | ✅ Supported   | Use Vision API for descriptions        |
| Scanned docs    | ✅ OCR Support | Use `extract_images=True` + OCR        |

#### Configuration Example:

```bash
# .env file
EXTRACT_IMAGES=true       # Enable image extraction
USE_VISION_API=true       # Use Vision API (recommended for quality)
VISION_MODEL=gpt-4o-mini  # Cost-effective vision model
OCR_LANGUAGE=eng+vie      # Languages for OCR fallback
```

---

## 4. Text Preprocessing

### Pipeline:

```python
class TextPreprocessor:
    def preprocess(text: str) -> PreprocessResult:
        # 1. Fix encoding issues (mojibake)
        text = fix_encoding(text)  # "Ã©" → "é"

        # 2. Normalize unicode
        text = unicodedata.normalize('NFKC', text)

        # 3. Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)

        # 4. Clean special characters (optional)
        # Keep: letters, numbers, punctuation

        return PreprocessResult(text=text, stats={...})
```

### Các xử lý cụ thể:

| Issue                 | Before           | After         |
| --------------------- | ---------------- | ------------- |
| Multiple spaces       | `hello    world` | `hello world` |
| Multiple newlines     | `\n\n\n\n`       | `\n\n`        |
| Unicode normalization | `ﬁ` (ligature)   | `fi`          |
| Encoding fix          | `CÃ´ng ty`       | `Công ty`     |

---

## 5. Chunking Strategies

### 5.1 Available Strategies

#### **Recursive Chunker** (Default fallback)

```python
# Separators theo thứ tự ưu tiên:
separators = [
    "\n\n\n",  # Section breaks
    "\n\n",    # Paragraphs
    "\n",      # Lines
    ". ",      # Sentences
    ", ",      # Clauses
    " ",       # Words
    ""         # Characters
]

# Algorithm:
1. Try split by first separator
2. If chunk > chunk_size: recursively split by next separator
3. Merge small chunks với overlap
```

#### **Semantic Chunker** (Recommended)

```python
# Respect document structure:
1. Detect sections (headers, numbered sections)
2. Keep section content together if possible
3. Split large sections by paragraphs
4. Maintain context với overlap

# Section detection patterns:
- Markdown: "# Header", "## Subheader"
- Numbered: "1. Introduction", "2.1 Methods"
- All caps: "INTRODUCTION", "METHODOLOGY"
```

#### **Sentence Chunker**

```python
# For highly structured content:
1. Split by sentences
2. Group sentences until chunk_size
3. Useful for: legal docs, Q&A pairs
```

### 5.2 Chunking Parameters

```python
DEFAULT_CHUNK_SIZE = 1000      # characters
DEFAULT_CHUNK_OVERLAP = 200    # characters

# Rationale:
# - 1000 chars ≈ 250 tokens ≈ 150-200 words
# - Fits well in context window
# - Overlap ensures continuity
```

### 5.3 Chunk Metadata

```python
@dataclass
class Chunk:
    content: str
    index: int           # Position in document
    start_char: int      # Character offset
    end_char: int
    metadata: {
        "chunker": "semantic",
        "section": "2.1 Phương pháp",
        "has_header": True,
        "char_count": 987,
        "word_count": 156
    }
```

---

## 6. Embedding

### Configuration

```python
EMBEDDING_MODEL = "text-embedding-3-large"
EMBEDDING_DIMENSIONS = 3072
```

### Tại sao chọn `text-embedding-3-large`:

| Model                      | Dimensions | MTEB Score | Cost            |
| -------------------------- | ---------- | ---------- | --------------- |
| text-embedding-3-small     | 1536       | 62.3%      | $0.02/1M tokens |
| **text-embedding-3-large** | 3072       | **64.6%**  | $0.13/1M tokens |
| text-embedding-ada-002     | 1536       | 61.0%      | $0.10/1M tokens |

**Lý do chọn:**

- ✅ Highest quality cho retrieval
- ✅ Better multilingual support (Vietnamese)
- ✅ Enterprise use case cần accuracy > cost
- ✅ 3072 dimensions capture more semantic nuance

### Vector Storage (Qdrant)

```python
# Collection config
VectorParams(
    size=3072,
    distance=Distance.COSINE  # Normalized similarity
)

# Payload structure per vector
{
    "document_id": "uuid",
    "chunk_index": 0,
    "content": "chunk text...",
    "department_ids": ["HR", "ADMIN"],
    "position_level": 3,
    "role_ids": ["MANAGER"],
    "file_type": "PDF",
    "ingested_at": "2024-01-15T10:30:00"
}
```

---

## 7. Retrieval & Access Control

### Search Flow

```python
def retrieve_chunks(query, user_context, top_k=5):
    # 1. Embed query
    query_vector = embeddings.embed_query(query)

    # 2. Build access filter
    filter = build_access_filter(user_context)

    # 3. Search
    results = qdrant.search(
        collection_name="enterprise_rag",
        query_vector=query_vector,
        limit=top_k,
        query_filter=filter
    )

    return format_results(results)
```

### Access Control Filter

```python
# User context
user = {
    "department_ids": ["ENGINEERING", "IT"],
    "position_level": 5,      # 1=intern, 10=CEO
    "role_ids": ["DEVELOPER", "TEAM_LEAD"]
}

# Generated Qdrant filter (OR logic)
filter = {
    "should": [
        # User thuộc department được phép
        {"key": "department_ids", "match": {"any": ["ENGINEERING", "IT"]}},

        # User có level >= document required level
        {"key": "position_level", "range": {"lte": 5}},

        # User có role được phép
        {"key": "role_ids", "match": {"any": ["DEVELOPER", "TEAM_LEAD"]}}
    ]
}
```

### Access Control Logic

```
Document: HR Policy (department_ids=["HR"], position_level=3)

User A: department=["HR"], level=5
  → ✅ Match department OR level >= 3

User B: department=["ENGINEERING"], level=2
  → ❌ No match (wrong dept AND level < 3)

User C: department=["ENGINEERING"], level=5
  → ✅ Match level >= 3 (even wrong dept)
```

---

## 8. Answer Generation

### LLM Configuration

```python
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0        # Deterministic
LLM_MAX_TOKENS = 2048
```

### System Prompt

```python
SYSTEM_PROMPT = """
Bạn là trợ lý AI nội bộ của công ty.
Trả lời câu hỏi dựa trên context được cung cấp.
Nếu không tìm thấy thông tin trong context, hãy nói rõ là không có thông tin.
Trả lời bằng tiếng Việt, ngắn gọn và chính xác.
"""
```

### Prompt Structure

```python
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": f"""
Context:
{chunk_1}

{chunk_2}

{chunk_3}

Câu hỏi: {user_question}
"""}
]
```

### Tại sao chọn GPT-4o-mini:

| Model           | Quality | Speed   | Cost               |
| --------------- | ------- | ------- | ------------------ |
| GPT-4o          | Highest | Medium  | $5/1M input        |
| **GPT-4o-mini** | Good    | Fast    | **$0.15/1M input** |
| GPT-3.5-turbo   | Medium  | Fastest | $0.50/1M input     |

**Lý do:**

- ✅ 33x cheaper than GPT-4o
- ✅ Sufficient quality for Q&A with good context
- ✅ Fast response time for interactive use
- ✅ Good Vietnamese language support

---

## 9. Quyết định kỹ thuật quan trọng

### 9.1 Tại sao dùng Qdrant?

| Vector DB  | Pros                                 | Cons                      |
| ---------- | ------------------------------------ | ------------------------- |
| **Qdrant** | Fast, filtering support, easy deploy | Less mature ecosystem     |
| Pinecone   | Managed, scalable                    | Expensive, vendor lock-in |
| Weaviate   | GraphQL, hybrid search               | Complex setup             |
| ChromaDB   | Simple, local                        | Limited scale             |

**Chọn Qdrant vì:**

- ✅ Rich filtering (essential for access control)
- ✅ Self-hosted option (data privacy)
- ✅ Good performance at scale
- ✅ Simple REST/gRPC API

### 9.2 Chunking Strategy Choice

```
Semantic > Recursive > Sentence

Semantic: Best for structured docs (policies, manuals)
Recursive: Good fallback for any content
Sentence: For legal/compliance docs
```

### 9.3 Overlap Rationale

```python
OVERLAP = 200  # ~20% of chunk_size

# Why overlap?
- Prevents context loss at chunk boundaries
- "The policy states that employees..." might be split
- Overlap ensures both chunks have full context
```

### 9.4 Access Control Design

```
Option A: Filter at DB level (chosen) ✅
  - Qdrant handles filtering
  - Scalable, fast
  - Security at data layer

Option B: Filter after retrieval ❌
  - Retrieve all, then filter
  - Slower, wasteful
  - Potential information leak
```

### 9.5 Sync vs Async Ingestion

```python
# POST /ingest - Async (recommended)
- Returns immediately
- Background processing
- Better UX for large files

# POST /ingest/sync - Sync
- Waits for completion
- Good for small files
- Testing/debugging
```

---

## Appendix: API Reference

### Ingest Document

```bash
POST /api/v1/ingest
Content-Type: application/json

{
    "document_id": "uuid-from-main-db",
    "file_path": "/data/docs/policy.pdf",
    "file_type": "PDF",
    "metadata": {
        "department_ids": ["HR", "ADMIN"],
        "position_level": 2,
        "role_ids": ["EMPLOYEE"]
    },
    "chunk_size": 1000,
    "chunk_overlap": 200,
    "chunking_strategy": "semantic"
}
```

### Query

```bash
POST /api/v1/query
Content-Type: application/json

{
    "question": "Chính sách nghỉ phép của công ty như thế nào?",
    "user_context": {
        "user_id": "user-123",
        "department_ids": ["ENGINEERING"],
        "position_level": 5,
        "role_ids": ["DEVELOPER"]
    },
    "top_k": 5
}
```

### Response

```json
{
  "answer": "Theo chính sách công ty, nhân viên được nghỉ phép 12 ngày/năm...",
  "sources": [
    {
      "content": "Điều 5: Chế độ nghỉ phép...",
      "document_id": "doc-456",
      "score": 0.89,
      "chunk_index": 3
    }
  ]
}
```
