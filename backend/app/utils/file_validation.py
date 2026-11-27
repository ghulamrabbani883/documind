
from pathlib import Path

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def validate_filename(filename: str | None) -> str:
    """
    Validate and normalize an uploaded filename.

    Returns the original basename without directory components.
    """
    if not filename or not filename.strip():
        raise ValueError("Filename cannot be empty.")

    # Handle both Unix and Windows-style paths.
    safe_filename = filename.replace("\\", "/").split("/")[-1].strip()

    if not safe_filename:
        raise ValueError("Invalid filename.")

    extension = Path(safe_filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {extension or 'no extension'}. "
            "Allowed formats are PDF, DOCX, and TXT."
        )

    return safe_filename


def validate_file_size(
    content: bytes,
    max_size_mb: int,
) -> None:
    """Ensure an uploaded file does not exceed the configured size."""
    if not content:
        raise ValueError("Uploaded file is empty.")

    max_size_bytes = max_size_mb * 1024 * 1024

    if len(content) > max_size_bytes:
        raise ValueError(
            f"File exceeds the maximum allowed size of {max_size_mb} MB."
        )
