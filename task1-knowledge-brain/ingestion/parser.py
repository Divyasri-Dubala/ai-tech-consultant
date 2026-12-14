"""HTML article parser extracting clean content, section hierarchy, tables, and image context."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag


@dataclass
class ExtractedImage:
    image_url: str
    alt_text: str
    nearby_text: str
    section_heading: str


@dataclass
class ExtractedSection:
    heading: str
    text: str
    image_urls: list[str] = field(default_factory=list)


@dataclass
class ParsedArticle:
    url: str
    title: str
    category: str
    folder: str
    content_text: str
    content_hash: str
    sections: list[ExtractedSection]
    images: list[ExtractedImage]


def _clean_text(text: str) -> str:
    return " ".join(text.split()).strip()


def _extract_table_markdown(table: Tag) -> str:
    rows_out: list[str] = []
    for tr in table.find_all("tr"):
        cells = [_clean_text(c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"])]
        if any(cells):
            rows_out.append(" | ".join(cells))
    return "\n".join(rows_out)


def parse_article_html(html: str, url: str) -> ParsedArticle:
    """Parse a Freshdesk / Brilliant Directories support HTML page into structured sections."""
    soup = BeautifulSoup(html, "lxml")

    # Remove chrome/navigation/scripts before extraction
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside"]):
        tag.decompose()

    # Breadcrumbs (Freshdesk typically uses .breadcrumb or ol.breadcrumb)
    category = ""
    folder = ""
    breadcrumb_links = soup.select(".breadcrumb a, nav[aria-label='breadcrumb'] a")
    if len(breadcrumb_links) >= 2:
        category = _clean_text(breadcrumb_links[-2].get_text())
        folder = _clean_text(breadcrumb_links[-1].get_text())
    elif len(breadcrumb_links) == 1:
        category = _clean_text(breadcrumb_links[0].get_text())

    # Title
    title_el = (
        soup.select_one("h1.heading, h1.article-title, article h1, .article-body h1, h1")
        or soup.find("title")
    )
    title = _clean_text(title_el.get_text()) if title_el else url.rsplit("/", 1)[-1]
    if " : " in title:
        title = title.split(" : ", 1)[0].strip()

    # Main article body container
    body = (
        soup.select_one(".article-body, #article-body, article .content, main article, main")
        or soup.body
        or soup
    )

    sections: list[ExtractedSection] = []
    images: list[ExtractedImage] = []
    seen_img_urls: set[str] = set()

    current_heading = "Overview"
    current_parts: list[str] = []
    current_img_urls: list[str] = []

    def flush_section() -> None:
        nonlocal current_parts, current_img_urls
        joined = "\n".join(p for p in current_parts if p.strip()).strip()
        if joined or current_img_urls:
            sections.append(
                ExtractedSection(
                    heading=current_heading,
                    text=joined,
                    image_urls=list(current_img_urls),
                )
            )
        current_parts = []
        current_img_urls = []

    # Walk structured block elements in document order
    block_tags = {"h1", "h2", "h3", "h4", "p", "ul", "ol", "table", "pre", "blockquote", "div"}
    processed_nodes: set[int] = set()

    for el in body.descendants:
        if not isinstance(el, Tag):
            continue
        if id(el) in processed_nodes:
            continue

        name = el.name.lower()
        if name in {"h1", "h2", "h3", "h4"}:
            heading_text = _clean_text(el.get_text(" ", strip=True))
            if heading_text and heading_text != title:
                flush_section()
                current_heading = heading_text
            processed_nodes.add(id(el))
            continue

        if name == "table":
            table_md = _extract_table_markdown(el)
            if table_md:
                current_parts.append(table_md)
            for desc in el.descendants:
                if isinstance(desc, Tag):
                    processed_nodes.add(id(desc))
            processed_nodes.add(id(el))
            continue

        if name in {"ul", "ol"}:
            items = []
            for li in el.find_all("li", recursive=False):
                li_txt = _clean_text(li.get_text(" ", strip=True))
                if li_txt:
                    items.append(f"- {li_txt}")
            if items:
                current_parts.append("\n".join(items))
            # still allow images inside lists to be captured
            for img in el.find_all("img"):
                _capture_image(
                    img, url, current_heading, current_parts, images, seen_img_urls, current_img_urls
                )
            for desc in el.descendants:
                if isinstance(desc, Tag):
                    processed_nodes.add(id(desc))
            processed_nodes.add(id(el))
            continue

        if name == "p":
            txt = _clean_text(el.get_text(" ", strip=True))
            if txt:
                current_parts.append(txt)
            for img in el.find_all("img"):
                _capture_image(
                    img, url, current_heading, current_parts, images, seen_img_urls, current_img_urls
                )
            for desc in el.descendants:
                if isinstance(desc, Tag):
                    processed_nodes.add(id(desc))
            processed_nodes.add(id(el))
            continue

        if name == "img":
            _capture_image(
                el, url, current_heading, current_parts, images, seen_img_urls, current_img_urls
            )
            processed_nodes.add(id(el))
            continue

        if name in {"pre", "blockquote"}:
            txt = _clean_text(el.get_text(" ", strip=True))
            if txt:
                current_parts.append(txt)
            for desc in el.descendants:
                if isinstance(desc, Tag):
                    processed_nodes.add(id(desc))
            processed_nodes.add(id(el))
            continue

    flush_section()

    # Fallback if article body used flat divs without p/h2 tags
    if not sections:
        fallback_text = _clean_text(body.get_text(" ", strip=True))
        if fallback_text:
            sections.append(ExtractedSection(heading="Overview", text=fallback_text))

    full_text = f"{title}\n\n" + "\n\n".join(
        f"## {s.heading}\n{s.text}" for s in sections if s.text
    )
    content_hash = hashlib.sha256(full_text.encode("utf-8")).hexdigest()

    return ParsedArticle(
        url=url,
        title=title,
        category=category,
        folder=folder,
        content_text=full_text.strip(),
        content_hash=content_hash,
        sections=sections,
        images=images,
    )


def _capture_image(
    img: Tag,
    base_url: str,
    heading: str,
    current_parts: list[str],
    images: list[ExtractedImage],
    seen_img_urls: set[str],
    current_img_urls: list[str],
) -> None:
    src = (img.get("src") or img.get("data-src") or "").strip()
    if not src or src.startswith("data:image/svg"):
        return
    abs_url = urljoin(base_url, src)
    lower = abs_url.lower()
    # Skip tiny icons / avatars / tracking pixels
    if any(skip in lower for skip in ["favicon", "avatar", "emoji", "pixel", "logo-small"]):
        return
    if abs_url in seen_img_urls:
        return
    seen_img_urls.add(abs_url)

    alt_text = _clean_text(str(img.get("alt") or ""))
    nearby = " ".join(current_parts[-2:])[-400:] if current_parts else ""
    images.append(
        ExtractedImage(
            image_url=abs_url,
            alt_text=alt_text,
            nearby_text=nearby,
            section_heading=heading,
        )
    )
    current_img_urls.append(abs_url)
