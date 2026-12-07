"""Parse PubMed XML responses into normalized biomedical documents."""

import xml.etree.ElementTree as ET
from datetime import date, datetime
from urllib.parse import quote

from biomedical_rag.schemas.document import BiomedicalDocument


def _extract_text(element: ET.Element | None) -> str:
    """Extract and normalize all text inside an XML element."""

    if element is None:
        return ""

    return " ".join("".join(element.itertext()).split())


def _parse_publication_date(article: ET.Element) -> date | None:
    """Extract a complete publication date from PubDate or ArticleDate."""
    publication_dates = (
        article.find(".//JournalIssue/PubDate"),
        article.find(".//ArticleDate"),
    )

    for pub_date in publication_dates:
        if pub_date is None:
            continue

        year_text = _extract_text(pub_date.find("Year"))
        month_text = _extract_text(pub_date.find("Month"))
        day_text = _extract_text(pub_date.find("Day"))

        if not (year_text and month_text and day_text):
            continue

        try:
            month = int(month_text)
        except ValueError:
            try:
                month = datetime.strptime(month_text[:3], "%b").month
            except ValueError:
                continue

        try:
            return date(int(year_text), month, int(day_text))
        except ValueError:
            continue

    return None


def parse_pubmed_article_xml(xml_content: str) -> BiomedicalDocument:
    """Parse one PubMed article XML document into a BiomedicalDocument."""

    try:
        root = ET.fromstring(xml_content)
    except ET.ParseError as exc:
        raise ValueError("Invalid PubMed XML content.") from exc

    article = root.find(".//PubmedArticle")

    if article is None:
        raise ValueError("No PubMed article found in XML content.")

    pmid = _extract_text(article.find(".//PMID"))
    title = _extract_text(article.find(".//ArticleTitle"))

    abstract_parts = [
        _extract_text(element) for element in article.findall(".//Abstract/AbstractText")
    ]
    abstract = "\n".join(part for part in abstract_parts if part)

    if not pmid:
        raise ValueError("PubMed article does not contain a PMID.")

    if not title:
        raise ValueError(f"PubMed article {pmid} does not contain a title.")

    if not abstract:
        raise ValueError(f"PubMed article {pmid} does not contain an abstract.")

    authors = []

    for author in article.findall(".//AuthorList/Author"):
        collective_name = _extract_text(author.find("CollectiveName"))

        if collective_name:
            authors.append(collective_name)
            continue

        name_parts = [
            _extract_text(author.find("ForeName")),
            _extract_text(author.find("LastName")),
        ]
        name = " ".join(part for part in name_parts if part)

        if name:
            authors.append(name)

    journal = _extract_text(article.find(".//Journal/Title")) or "PubMed"

    publication_types = [
        _extract_text(element)
        for element in article.findall(".//PublicationTypeList/PublicationType")
    ]

    mesh_headings = [
        _extract_text(element)
        for element in article.findall(".//MeshHeadingList/MeshHeading/DescriptorName")
    ]

    mesh_qualifiers = [
        _extract_text(element)
        for element in article.findall(".//MeshHeadingList/MeshHeading/QualifierName")
    ]

    metadata = {
        "publication_types": ", ".join(item for item in publication_types if item),
        "mesh_headings": "; ".join(item for item in mesh_headings if item),
        "mesh_qualifiers": "; ".join(item for item in mesh_qualifiers if item),
    }

    metadata = {key: value for key, value in metadata.items() if value}

    return BiomedicalDocument(
        document_id=f"pubmed:{pmid}",
        title=title,
        abstract=abstract,
        source=journal,
        source_id=pmid,
        published_date=_parse_publication_date(article),
        authors=authors,
        url=f"https://pubmed.ncbi.nlm.nih.gov/{quote(pmid)}/",
        metadata=metadata,
    )
