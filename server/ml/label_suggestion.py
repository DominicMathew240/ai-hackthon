def normalize_selection_box(selection):
    """Normalize selection box coordinates."""
    if not selection:
        return None
    try:
        return {
            "x": float(selection.get("x", 0)),
            "y": float(selection.get("y", 0)),
            "width": float(selection.get("width", 100)),
            "height": float(selection.get("height", 100))
        }
    except (ValueError, TypeError):
        return None
