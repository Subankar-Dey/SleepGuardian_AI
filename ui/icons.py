"""Small, locally bundled Lucide-style SVG helpers."""
from __future__ import annotations


_PATHS = {
    "moon-stars": '<path d="M20.9 13A9 9 0 0 1 11 3.1 9 9 0 1 0 20.9 13Z"/><path d="M16 3v4M14 5h4M19 8v3M17.5 9.5h3"/>',
    "home": '<path d="m3 10 9-7 9 7"/><path d="M5 9v12h14V9"/><path d="M9 21v-7h6v7"/>',
    "image": '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="m21 15-5-5L5 21"/>',
    "video": '<rect x="3" y="5" width="13" height="14" rx="2"/><path d="m16 10 5-3v10l-5-3"/>',
    "layers": '<path d="m12 3 9 5-9 5-9-5 9-5Z"/><path d="m3 12 9 5 9-5M3 16l9 5 9-5"/>',
    "chart": '<path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-5 5"/><path d="M17 9h2v2"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.7 4 3 9 3s9-1.3 9-3V5"/><path d="M3 12c0 1.7 4 3 9 3s9-1.3 9-3"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
    "bed": '<path d="M2 4v17M2 8h17a3 3 0 0 1 3 3v10M2 17h20"/><path d="M6 8v4M10 8v4"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "check": '<path d="M22 11.1V12a10 10 0 1 1-5.9-9.2"/><path d="m9 11 3 3L22 4"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42"/>',
    "moon": '<path d="M20.9 13A9 9 0 0 1 11 3.1 9 9 0 1 0 20.9 13Z"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m17 8-5-5-5 5M12 3v12"/>',
    "sparkles": '<path d="m12 3 1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3Z"/><path d="m19 14 1.1 2.9L23 18l-2.9 1.1L19 22l-1.1-2.9L15 18l2.9-1.1L19 14ZM5 2l.7 2.3L8 5l-2.3.7L5 8l-.7-2.3L2 5l2.3-.7L5 2Z"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "brain": '<path d="M12 18V5a3 3 0 0 0-5.8-1A4 4 0 0 0 4 11a4 4 0 0 0 2 7.5 3 3 0 0 0 6 0"/><path d="M12 18V5a3 3 0 0 1 5.8-1A4 4 0 0 1 20 11a4 4 0 0 1-2 7.5 3 3 0 0 1-6 0"/>',
}


def icon_svg(name: str, size: int = 24, stroke: str = "currentColor") -> str:
    """Return a sanitized inline SVG for a known icon name."""
    paths = _PATHS.get(name)
    if paths is None:
        return ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(size)}" '
        f'height="{int(size)}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{stroke}" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true">{paths}</svg>'
    )


def page_header(eyebrow: str, title: str, description: str, icon: str) -> str:
    """Build a shared, accessible page heading using an allowlisted icon."""
    return (
        f'<div class="sg-eyebrow">{eyebrow}</div>'
        f'<div class="sg-title-row"><span class="sg-title-icon">{icon_svg(icon)}</span>'
        f'<h1 class="sg-page-title">{title}</h1></div>'
        f'<p class="sg-page-desc">{description}</p>'
    )


def render_page_header(st, eyebrow: str, title: str, description: str, icon: str) -> None:
    st.markdown(page_header(eyebrow, title, description, icon), unsafe_allow_html=True)
