"""Stage C: Offline dataset inventory, encoding/delimiter checks, and pre-pandas header audit."""

from __future__ import annotations

import csv
import io
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd

from dataset_inspection.config import InspectionConfig, compute_file_sha256
from dataset_inspection.governance import RestrictedSafeLogger, sanitize_exception

TABULAR_TEXT_EXTENSIONS = {".csv", ".tsv", ".txt"}
EXCEL_EXTENSIONS = {".xlsx", ".xls"}
DOC_EXTENSIONS = {".md", ".pdf", ".json"}
ARCHIVE_EXTENSIONS = {".zip", ".tar", ".gz"}


@dataclass
class ColumnMapping:
    """Mapping between original raw header name and internal unique column key."""

    internal_name: str
    original_name: str
    column_index: int
    is_duplicate_header: bool
    is_blank_header: bool


@dataclass
class LoadedTable:
    """In-memory representation of a validated tabular dataset table (read-only raw strings)."""

    table_name: str
    file_relative_path: str
    sheet_name: str | None
    role: str
    df: pd.DataFrame
    column_mappings: list[ColumnMapping]
    raw_headers: list[str]
    duplicate_headers: dict[str, int]
    blank_headers_count: int
    jagged_row_count: int
    row_count: int
    column_count: int
    encoding_used: str | None = None
    delimiter_used: str | None = None


@dataclass
class FileInventoryRecord:
    """Metadata and structural audit record for one discovered dataset file."""

    filename: str
    relative_path: str
    extension: str
    size_bytes: int
    sha256: str
    is_supported_format: bool
    file_role: str
    load_status: str
    encoding_detected: str | None = None
    delimiter_detected: str | None = None
    sheet_names: list[str] = field(default_factory=list)
    row_count: int | None = None
    column_count: int | None = None
    duplicate_headers_detected: bool = False
    duplicate_header_names: list[str] = field(default_factory=list)
    blank_or_malformed_headers_count: int = 0
    jagged_rows_count: int = 0
    warnings: list[str] = field(default_factory=list)
    error_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into JSON/CSV-friendly dictionary."""
        return {
            "filename": self.filename,
            "relative_path": self.relative_path,
            "extension": self.extension,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "is_supported_format": self.is_supported_format,
            "file_role": self.file_role,
            "load_status": self.load_status,
            "encoding_detected": self.encoding_detected,
            "delimiter_detected": self.delimiter_detected,
            "sheet_names": ";".join(self.sheet_names),
            "row_count": self.row_count,
            "column_count": self.column_count,
            "duplicate_headers_detected": self.duplicate_headers_detected,
            "duplicate_header_names": ";".join(self.duplicate_header_names),
            "blank_or_malformed_headers_count": self.blank_or_malformed_headers_count,
            "jagged_rows_count": self.jagged_rows_count,
            "warnings": "; ".join(self.warnings),
            "error_note": self.error_note,
        }


def _classify_preliminary_role(rel_path: str, ext: str) -> str:
    """Classify discovered file role from path conventions before content loading."""
    lower = rel_path.lower()
    stem = Path(lower).stem

    if ext in ARCHIVE_EXTENSIONS:
        return "archive"
    if ext not in TABULAR_TEXT_EXTENSIONS and ext not in EXCEL_EXTENSIONS:
        if ext in DOC_EXTENSIONS:
            return "documentation"
        return "unexpected"

    if any(tok in stem for tok in ("dict", "codebook", "variable", "schema", "glossary")):
        return "data_dictionary"
    if any(tok in stem for tok in ("readme", "license", "notice", "sha256", "changelog")):
        return "documentation"
    if ext == ".txt" and any(tok in stem for tok in ("doc", "note", "info")):
        return "documentation"
    if any(tok in stem for tok in ("_md", "medication", "meds", "drug", "prescription")):
        return "medication_table"
    if stem in {"dat", "data", "clinical", "main", "cohort", "heart_failure"}:
        return "main_clinical_table"
    return "secondary_table"


def _detect_encoding(raw_bytes: bytes) -> tuple[str | None, str | None]:
    """Detect text encoding safely without modifying input bytes."""
    if len(raw_bytes) == 0:
        return "utf-8", ""
    if b"\x00" in raw_bytes[:4096]:
        return None, None
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        try:
            return "utf-8-sig", raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            pass
    for enc in ("utf-8", "gb18030", "cp1252", "latin-1"):
        try:
            return enc, raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return None, None


def _detect_delimiter(sample_lines: list[str], ext: str) -> str:
    """Choose the most plausible column delimiter across candidate separators."""
    default_delim = "\t" if ext == ".tsv" else ","
    non_empty = [ln for ln in sample_lines if ln.strip()]
    if not non_empty:
        return default_delim

    candidates = ["\t", ",", ";", "|"] if ext == ".tsv" else [",", "\t", ";", "|"]
    best_delim = default_delim
    best_score = -1.0
    for delim in candidates:
        try:
            counts = [len(next(csv.reader([ln], delimiter=delim))) for ln in non_empty[:10]]
        except csv.Error:
            continue
        if not counts:
            continue
        first = counts[0]
        if first <= 1:
            continue
        consistency = sum(1 for c in counts if c == first) / len(counts)
        score = consistency * 100.0 + min(first, 50)
        if delim == default_delim:
            score += 0.5
        if score > best_score:
            best_score = score
            best_delim = delim
    return best_delim


def _build_column_mappings(raw_headers: list[str]) -> tuple[list[ColumnMapping], dict[str, int], int]:
    """Create internal unique keys while recording duplicate and blank/auto headers."""
    stripped = [h.strip() for h in raw_headers]
    counts = Counter(stripped)
    duplicate_counts = {name: cnt for name, cnt in counts.items() if name != "" and cnt > 1}
    seen: Counter[str] = Counter()
    mappings: list[ColumnMapping] = []
    blank_count = 0

    for idx, orig in enumerate(raw_headers):
        clean = orig.strip()
        is_blank = clean == "" or clean.lower().startswith("unnamed:")
        if is_blank:
            blank_count += 1
        seen[clean] += 1
        is_dup = clean != "" and counts[clean] > 1
        if clean == "":
            internal = f"__blank_col_{idx}"
        elif counts[clean] > 1:
            internal = f"{clean}__dup{seen[clean]}"
        else:
            internal = clean
        mappings.append(
            ColumnMapping(
                internal_name=internal,
                original_name=orig,
                column_index=idx,
                is_duplicate_header=is_dup,
                is_blank_header=is_blank,
            )
        )
    return mappings, duplicate_counts, blank_count


def _rows_to_dataframe(
    raw_headers: list[str],
    data_rows: list[list[str]],
) -> tuple[pd.DataFrame, list[ColumnMapping], dict[str, int], int, int]:
    """Normalize jagged rows against raw headers into a string-typed DataFrame."""
    mappings, dup_counts, blank_count = _build_column_mappings(raw_headers)
    n_cols = len(raw_headers)
    jagged_count = 0
    padded_rows: list[list[str]] = []
    for row in data_rows:
        if len(row) != n_cols:
            jagged_count += 1
        if len(row) < n_cols:
            padded_rows.append(row + [""] * (n_cols - len(row)))
        elif len(row) > n_cols:
            padded_rows.append(row[:n_cols])
        else:
            padded_rows.append(row)

    internal_cols = [m.internal_name for m in mappings]
    df = pd.DataFrame(padded_rows, columns=internal_cols, dtype=object)
    return df, mappings, dup_counts, blank_count, jagged_count


def _parse_delimited_text(
    path: Path,
    rel_path: str,
    ext: str,
    role: str,
) -> tuple[FileInventoryRecord, list[LoadedTable]]:
    """Inspect and load a CSV/TSV/TXT file using pre-pandas raw header parsing."""
    size_bytes = path.stat().st_size
    sha256 = compute_file_sha256(path)
    base = FileInventoryRecord(
        filename=path.name,
        relative_path=rel_path,
        extension=ext,
        size_bytes=size_bytes,
        sha256=sha256,
        is_supported_format=True,
        file_role=role,
        load_status="PENDING",
    )

    if size_bytes == 0:
        base.load_status = "EMPTY_FILE"
        base.warnings.append("Zero-byte file detected.")
        return base, []

    raw_bytes = path.read_bytes()
    encoding, decoded = _detect_encoding(raw_bytes)
    if encoding is None or decoded is None:
        base.load_status = "UNREADABLE"
        base.error_note = "Binary bytes or unsupported character encoding detected."
        base.warnings.append("File could not be decoded as valid text.")
        return base, []

    base.encoding_detected = encoding

    if role == "documentation":
        base.load_status = "NON_TABULAR"
        return base, []

    lines = decoded.splitlines()
    if ext == ".txt":
        # Treat plain prose .txt without multi-column delimiter consistency as documentation.
        sample_delim = _detect_delimiter(lines[:15], ext)
        try:
            col_counts = [
                len(next(csv.reader([ln], delimiter=sample_delim)))
                for ln in lines[:10]
                if ln.strip()
            ]
        except csv.Error:
            col_counts = [1]
        if not col_counts or max(col_counts) <= 1 or len(set(col_counts)) > 2:
            base.file_role = "documentation"
            base.load_status = "NON_TABULAR"
            return base, []

    delim = _detect_delimiter(lines[:20], ext)
    base.delimiter_detected = "\\t" if delim == "\t" else delim

    try:
        rows = list(csv.reader(io.StringIO(decoded), delimiter=delim))
    except csv.Error as exc:
        base.load_status = "MALFORMED"
        base.error_note = sanitize_exception(exc, "Delimited text parse failure")
        base.warnings.append("Malformed delimited text structure.")
        return base, []

    # Drop trailing completely empty lines while keeping header line.
    while rows and len(rows) > 1 and all(cell == "" for cell in rows[-1]):
        rows.pop()

    if not rows or (len(rows) == 1 and all(c.strip() == "" for c in rows[0])):
        base.load_status = "EMPTY_FILE"
        base.warnings.append("No usable header or records found.")
        return base, []

    raw_headers = rows[0]
    data_rows = rows[1:]
    df, mappings, dup_counts, blank_count, jagged_count = _rows_to_dataframe(raw_headers, data_rows)

    if dup_counts:
        base.duplicate_headers_detected = True
        base.duplicate_header_names = sorted(dup_counts.keys())
        base.warnings.append(
            f"Duplicate column headers detected pre-pandas ({len(dup_counts)} duplicated names)."
        )
    if blank_count > 0:
        base.blank_or_malformed_headers_count = blank_count
        base.warnings.append(
            f"Blank or auto-index column headers detected ({blank_count} columns)."
        )
    if jagged_count > 0:
        base.jagged_rows_count = jagged_count
        base.warnings.append(
            f"Jagged rows detected with mismatched column count ({jagged_count} rows)."
        )

    base.row_count = int(len(df))
    base.column_count = int(len(raw_headers))
    if base.row_count == 0:
        base.load_status = "HEADER_ONLY"
        base.warnings.append("File contains header row but zero data records.")
    elif jagged_count > 0 and jagged_count == base.row_count and base.column_count == 1:
        base.load_status = "MALFORMED"
        base.warnings.append("All rows failed structural column alignment.")
    else:
        base.load_status = "LOADED"

    # Refine dictionary role from headers if initially classified secondary_table.
    header_lower = {h.strip().lower() for h in raw_headers}
    if role == "secondary_table" and (
        ({"variable", "description"} & header_lower and len(header_lower & {"definition", "description", "meaning", "unit", "units"}) >= 1)
        or ({"column_name", "definition"} <= header_lower)
    ):
        role = "data_dictionary"
        base.file_role = "data_dictionary"

    loaded = LoadedTable(
        table_name=rel_path,
        file_relative_path=rel_path,
        sheet_name=None,
        role=role,
        df=df,
        column_mappings=mappings,
        raw_headers=raw_headers,
        duplicate_headers=dup_counts,
        blank_headers_count=blank_count,
        jagged_row_count=jagged_count,
        row_count=base.row_count,
        column_count=base.column_count,
        encoding_used=encoding,
        delimiter_used=base.delimiter_detected,
    )
    return base, [loaded]


def _parse_excel_file(
    path: Path,
    rel_path: str,
    ext: str,
    role: str,
) -> tuple[FileInventoryRecord, list[LoadedTable]]:
    """Inspect and load an Excel workbook safely without modifying the file."""
    size_bytes = path.stat().st_size
    sha256 = compute_file_sha256(path)
    base = FileInventoryRecord(
        filename=path.name,
        relative_path=rel_path,
        extension=ext,
        size_bytes=size_bytes,
        sha256=sha256,
        is_supported_format=True,
        file_role=role,
        load_status="PENDING",
    )
    if size_bytes == 0:
        base.load_status = "EMPTY_FILE"
        base.warnings.append("Zero-byte Excel file detected.")
        return base, []

    if ext == ".xls":
        base.load_status = "UNREADABLE"
        base.error_note = "Legacy .xls binary format requires manual conversion to .xlsx or .csv."
        base.warnings.append("Legacy .xls format not supported natively by openpyxl.")
        return base, []

    try:
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    except Exception as exc:  # noqa: BLE001
        base.load_status = "MALFORMED"
        base.error_note = sanitize_exception(exc, "Excel workbook load failure")
        base.warnings.append("Workbook is corrupted or unreadable.")
        return base, []

    loaded_tables: list[LoadedTable] = []
    total_rows = 0
    first_cols: int | None = None
    dup_names_all: set[str] = set()
    blank_total = 0
    jagged_total = 0

    try:
        base.sheet_names = list(workbook.sheetnames)
        for sheet_name in workbook.sheetnames:
            sheet = workbook[sheet_name]
            raw_rows: list[list[str]] = []
            for row in sheet.iter_rows(values_only=True):
                cells = ["" if cell is None else str(cell) for cell in row]
                if any(c != "" for c in cells):
                    raw_rows.append(cells)
            if not raw_rows:
                continue
            raw_headers = raw_rows[0]
            data_rows = raw_rows[1:]
            df, mappings, dup_counts, blank_count, jagged_count = _rows_to_dataframe(
                raw_headers, data_rows
            )
            dup_names_all.update(dup_counts.keys())
            blank_total += blank_count
            jagged_total += jagged_count
            total_rows += len(df)
            if first_cols is None:
                first_cols = len(raw_headers)
            table_id = rel_path if len(workbook.sheetnames) == 1 else f"{rel_path}::{sheet_name}"
            loaded_tables.append(
                LoadedTable(
                    table_name=table_id,
                    file_relative_path=rel_path,
                    sheet_name=sheet_name,
                    role=role,
                    df=df,
                    column_mappings=mappings,
                    raw_headers=raw_headers,
                    duplicate_headers=dup_counts,
                    blank_headers_count=blank_count,
                    jagged_row_count=jagged_count,
                    row_count=int(len(df)),
                    column_count=int(len(raw_headers)),
                )
            )
    finally:
        workbook.close()

    if not loaded_tables:
        base.load_status = "EMPTY_FILE"
        base.warnings.append("Excel workbook contains no non-empty sheets.")
        return base, []

    base.row_count = total_rows
    base.column_count = first_cols
    base.duplicate_headers_detected = len(dup_names_all) > 0
    base.duplicate_header_names = sorted(dup_names_all)
    base.blank_or_malformed_headers_count = blank_total
    base.jagged_rows_count = jagged_total
    base.load_status = "HEADER_ONLY" if total_rows == 0 else "LOADED"
    if base.duplicate_headers_detected:
        base.warnings.append(
            f"Duplicate column headers detected across workbook ({len(dup_names_all)} names)."
        )
    if blank_total > 0:
        base.warnings.append(f"Blank or auto-index headers detected ({blank_total} columns).")
    return base, loaded_tables


def discover_and_load_dataset(
    data_dir: Path,
    config: InspectionConfig,
    logger: RestrictedSafeLogger,
) -> dict[str, Any]:
    """Discover all files in data_dir, verify format/structure, and load tabular datasets."""
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    iterator = data_dir.rglob("*") if config.recursive_discovery else data_dir.glob("*")
    all_files = sorted((p for p in iterator if p.is_file()), key=lambda p: p.relative_to(data_dir).as_posix())

    inventory_records: list[FileInventoryRecord] = []
    loaded_tables: list[LoadedTable] = []

    for path in all_files:
        rel_path = path.relative_to(data_dir).as_posix()
        ext = path.suffix.lower()
        is_supported = ext in config.supported_extensions
        role = _classify_preliminary_role(rel_path, ext)

        if ext in TABULAR_TEXT_EXTENSIONS:
            record, tables = _parse_delimited_text(path, rel_path, ext, role)
            inventory_records.append(record)
            loaded_tables.extend(tables)
        elif ext in EXCEL_EXTENSIONS:
            record, tables = _parse_excel_file(path, rel_path, ext, role)
            inventory_records.append(record)
            loaded_tables.extend(tables)
        else:
            status = "NON_TABULAR" if is_supported else "UNSUPPORTED_FORMAT"
            warnings = [] if is_supported else [f"Unexpected/unsupported file extension: {ext or '(none)'}"]
            inventory_records.append(
                FileInventoryRecord(
                    filename=path.name,
                    relative_path=rel_path,
                    extension=ext,
                    size_bytes=path.stat().st_size,
                    sha256=compute_file_sha256(path),
                    is_supported_format=is_supported,
                    file_role=role,
                    load_status=status,
                    warnings=warnings,
                )
            )

    # If no table was explicitly named main_clinical_table, promote largest non-dict/non-med table.
    clinical_candidates = [t for t in loaded_tables if t.role == "main_clinical_table"]
    if not clinical_candidates:
        secondary = [
            t for t in loaded_tables if t.role == "secondary_table" and t.row_count > 0
        ]
        if secondary:
            largest = max(secondary, key=lambda t: (t.column_count, t.row_count))
            largest.role = "main_clinical_table"
            for rec in inventory_records:
                if rec.relative_path == largest.file_relative_path:
                    rec.file_role = "main_clinical_table"

    primary_tables = [t for t in loaded_tables if t.role == "main_clinical_table"]
    primary_table = primary_tables[0] if primary_tables else None

    expected = config.expected_documentation
    observed_rows = primary_table.row_count if primary_table else None
    observed_cols = primary_table.column_count if primary_table else None
    comparison_notes: list[str] = []
    comparison_status = "UNVERIFIABLE_NO_PRIMARY_TABLE"

    if primary_table is not None:
        discrepancy = False
        if expected.expected_patient_count is not None and observed_rows != expected.expected_patient_count:
            discrepancy = True
            comparison_notes.append(
                f"Primary table '{primary_table.table_name}' has {observed_rows} records vs "
                f"published expectation of {expected.expected_patient_count} patients "
                "(row count does not establish unique patient count before identity verification)."
            )
        if expected.expected_variable_range is not None and observed_cols is not None:
            low, high = expected.expected_variable_range
            if not (low <= observed_cols <= high):
                discrepancy = True
                comparison_notes.append(
                    f"Primary table '{primary_table.table_name}' has {observed_cols} columns vs "
                    f"published range [{low}, {high}]."
                )
        comparison_status = "DISCREPANCY_DETECTED" if discrepancy else "MATCHES_PUBLISHED_COUNTS"
        if not discrepancy:
            comparison_notes.append(
                "Observed primary table row and column counts match published reference range "
                "(patient-level uniqueness still subject to Stage E identity audit)."
            )

    logger.info(
        "STAGE",
        f"Stage C completed: discovered {len(inventory_records)} files, loaded {len(loaded_tables)} tabular datasets.",
    )

    return {
        "file_paths": all_files,
        "inventory_records": inventory_records,
        "loaded_tables": loaded_tables,
        "dimension_comparison": {
            "published_source": expected.published_source,
            "expected_patient_count": expected.expected_patient_count,
            "expected_variable_range": list(expected.expected_variable_range)
            if expected.expected_variable_range
            else None,
            "primary_table_name": primary_table.table_name if primary_table else None,
            "observed_primary_rows": observed_rows,
            "observed_primary_columns": observed_cols,
            "comparison_status": comparison_status,
            "notes": comparison_notes,
        },
    }
