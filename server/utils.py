import re
from typing import Optional


def slugify(value: Optional[str]) -> Optional[str]:
    """Create a filesystem-safe slug from a project or location name.

    - lowercases, replaces non-alphanumerics with hyphens, collapses multiple
      hyphens, and trims to 80 chars.
    - returns None for empty or None input.
    """
    if value is None:
        return None
    s = str(value).strip().lower()
    if not s:
        return None
    # Replace non-alphanumeric characters with hyphens
    s = re.sub(r"[^a-z0-9]+", "-", s)
    # Collapse multiple hyphens
    s = re.sub(r"-+", "-", s)
    s = s.strip("-")
    if not s:
        return None
    if len(s) > 80:
        s = s[:80].rstrip("-")
    return s
