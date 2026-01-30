"""
Excel (.xlsx, .xls) document loader with structured data extraction.
"""
from typing import List, Dict, Any
from .base_loader import BaseLoader, LoadedDocument, DocumentMetadata

try:
    import openpyxl
    from openpyxl.utils import get_column_letter
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False


class ExcelLoader(BaseLoader):
    """Loader for Excel spreadsheets (.xlsx, .xls)."""

    supported_extensions = ['.xlsx', '.xls']

    def __init__(self, include_formulas: bool = False, include_empty_cells: bool = False):
        if not OPENPYXL_AVAILABLE:
            raise ImportError(
                "openpyxl is required for Excel files. "
                "Install with: pip install openpyxl"
            )
        self.include_formulas = include_formulas
        self.include_empty_cells = include_empty_cells

    def load(self, file_path: str) -> LoadedDocument:
        """Load Excel file and convert to structured text."""
        self.validate_file(file_path)

        workbook = openpyxl.load_workbook(file_path, data_only=not self.include_formulas)
        metadata = self.extract_metadata(file_path)

        content_parts = []
        tables_data = []

        for sheet_name in workbook.sheetnames:
            sheet = workbook[sheet_name]

            # Add sheet header
            content_parts.append(f"\n## Sheet: {sheet_name}\n")

            # Extract data from sheet
            sheet_content, table_data = self._extract_sheet_content(sheet)
            content_parts.append(sheet_content)

            tables_data.append({
                "sheet_name": sheet_name,
                "rows": sheet.max_row,
                "cols": sheet.max_column,
                "data": table_data
            })

        return LoadedDocument(
            content='\n'.join(content_parts),
            metadata=metadata,
            tables=tables_data
        )

    def extract_metadata(self, file_path: str) -> DocumentMetadata:
        """Extract metadata from Excel file."""
        file_info = self.get_file_info(file_path)
        workbook = openpyxl.load_workbook(file_path, read_only=True)

        props = workbook.properties

        return DocumentMetadata(
            file_name=file_info["file_name"],
            file_type=file_info["file_type"],
            file_size=file_info["file_size"],
            file_path=file_info["file_path"],
            title=props.title or None,
            author=props.creator or None,
            subject=props.subject or None,
            keywords=self._parse_keywords(props.keywords),
            extra={
                "sheet_count": len(workbook.sheetnames),
                "sheet_names": workbook.sheetnames,
                "created": props.created.isoformat() if props.created else None,
                "modified": props.modified.isoformat() if props.modified else None,
                "last_modified_by": props.lastModifiedBy,
            }
        )

    def _extract_sheet_content(self, sheet) -> tuple:
        """Extract content from a single sheet."""
        rows = []
        table_data = []

        headers = None

        for row_idx, row in enumerate(sheet.iter_rows(min_row=1, max_row=sheet.max_row,
                                                       max_col=sheet.max_column), 1):
            cell_values = []
            for cell in row:
                value = cell.value
                if value is None:
                    value = "" if self.include_empty_cells else ""
                else:
                    value = str(value).strip()
                cell_values.append(value)

            # Skip completely empty rows
            if not any(cell_values):
                continue

            # First non-empty row as headers
            if headers is None:
                headers = cell_values
                rows.append(' | '.join(headers))
                rows.append(' | '.join(['---'] * len(headers)))
            else:
                rows.append(' | '.join(cell_values))

            table_data.append(cell_values)

        return '\n'.join(rows), table_data

    def _parse_keywords(self, keywords_str: str) -> List[str]:
        """Parse keywords string into list."""
        if not keywords_str:
            return []
        return [k.strip() for k in keywords_str.split(',') if k.strip()]


class CSVLoader(BaseLoader):
    """Loader for CSV files."""

    supported_extensions = ['.csv', '.tsv']

    def __init__(self, encoding: str = 'utf-8', delimiter: str = None):
        self.encoding = encoding
        self.delimiter = delimiter

    def load(self, file_path: str) -> LoadedDocument:
        """Load CSV file and convert to structured text."""
        self.validate_file(file_path)

        import csv
        from pathlib import Path

        metadata = self.extract_metadata(file_path)

        delimiter = self.delimiter
        if delimiter is None:
            delimiter = '\t' if file_path.endswith('.tsv') else ','

        content_parts = []
        table_data = []

        with open(file_path, 'r', encoding=self.encoding, newline='') as f:
            reader = csv.reader(f, delimiter=delimiter)
            headers = None

            for row_idx, row in enumerate(reader):
                if row_idx == 0:
                    headers = row
                    content_parts.append(' | '.join(headers))
                    content_parts.append(' | '.join(['---'] * len(headers)))
                else:
                    content_parts.append(' | '.join(row))
                table_data.append(row)

        return LoadedDocument(
            content='\n'.join(content_parts),
            metadata=metadata,
            tables=[{"data": table_data, "headers": headers}]
        )

    def extract_metadata(self, file_path: str) -> DocumentMetadata:
        """Extract metadata from CSV file."""
        file_info = self.get_file_info(file_path)

        # Count rows
        with open(file_path, 'r', encoding=self.encoding) as f:
            row_count = sum(1 for _ in f)

        return DocumentMetadata(
            file_name=file_info["file_name"],
            file_type=file_info["file_type"],
            file_size=file_info["file_size"],
            file_path=file_info["file_path"],
            extra={
                "row_count": row_count,
                "encoding": self.encoding
            }
        )
