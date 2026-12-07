from datetime import date

import pytest

from biomedical_rag.parsing.pubmed_xml import parse_pubmed_article_xml

VALID_PUBMED_XML = """
<PubmedArticleSet>
    <PubmedArticle>
        <MedlineCitation>
            <PMID>12345678</PMID>
            <Article>
                <Journal>
                    <Title>Journal of Biomedical Research</Title>
                    <JournalIssue>
                        <PubDate>
                            <Year>2025</Year>
                            <Month>Jan</Month>
                            <Day>15</Day>
                        </PubDate>
                    </JournalIssue>
                </Journal>
                <ArticleTitle>Example Biomedical Study</ArticleTitle>
                <Abstract>
                    <AbstractText Label="BACKGROUND">
                        Background information about the study.
                    </AbstractText>
                    <AbstractText Label="METHODS">
                        Methods used in the research.
                    </AbstractText>
                </Abstract>
                <AuthorList>
                    <Author>
                        <ForeName>John</ForeName>
                        <LastName>Smith</LastName>
                    </Author>
                    <Author>
                        <CollectiveName>Biomedical Research Group</CollectiveName>
                    </Author>
                </AuthorList>
                <PublicationTypeList>
                    <PublicationType>Journal Article</PublicationType>
                    <PublicationType>Review</PublicationType>
                </PublicationTypeList>
            </Article>
        </MedlineCitation>
    </PubmedArticle>
</PubmedArticleSet>
"""


def test_parse_valid_pubmed_article():
    document = parse_pubmed_article_xml(VALID_PUBMED_XML)

    assert document.document_id == "pubmed:12345678"
    assert document.source_id == "12345678"
    assert document.title == "Example Biomedical Study"
    assert document.source == "Journal of Biomedical Research"
    assert document.published_date == date(2025, 1, 15)
    assert document.authors == [
        "John Smith",
        "Biomedical Research Group",
    ]
    assert "Background information" in document.abstract
    assert "Methods used" in document.abstract
    assert document.metadata["publication_types"] == "Journal Article, Review"
    assert str(document.url) == "https://pubmed.ncbi.nlm.nih.gov/12345678/"


def test_parse_numeric_publication_month():
    xml = VALID_PUBMED_XML.replace("<Month>Jan</Month>", "<Month>2</Month>")

    document = parse_pubmed_article_xml(xml)

    assert document.published_date == date(2025, 2, 15)


def test_parse_incomplete_publication_date():
    xml = VALID_PUBMED_XML.replace(
        "<Day>15</Day>",
        "",
    )

    document = parse_pubmed_article_xml(xml)

    assert document.published_date is None


def test_parse_missing_publication_date():
    xml = VALID_PUBMED_XML.replace(
        """
                        <PubDate>
                            <Year>2025</Year>
                            <Month>Jan</Month>
                            <Day>15</Day>
                        </PubDate>
        """,
        "",
    )

    document = parse_pubmed_article_xml(xml)

    assert document.published_date is None


def test_parse_missing_article():
    with pytest.raises(ValueError, match="No PubMed article found"):
        parse_pubmed_article_xml("<PubmedArticleSet />")


def test_parse_invalid_xml():
    with pytest.raises(ValueError, match="Invalid PubMed XML"):
        parse_pubmed_article_xml("<PubmedArticleSet>")


def test_parse_article_without_pmid():
    xml = VALID_PUBMED_XML.replace("<PMID>12345678</PMID>", "")

    with pytest.raises(ValueError, match="does not contain a PMID"):
        parse_pubmed_article_xml(xml)


def test_parse_article_without_title():
    xml = VALID_PUBMED_XML.replace(
        "<ArticleTitle>Example Biomedical Study</ArticleTitle>",
        "",
    )

    with pytest.raises(ValueError, match="does not contain a title"):
        parse_pubmed_article_xml(xml)


def test_parse_article_without_abstract():
    xml = VALID_PUBMED_XML.replace(
        """
                <Abstract>
                    <AbstractText Label="BACKGROUND">
                        Background information about the study.
                    </AbstractText>
                    <AbstractText Label="METHODS">
                        Methods used in the research.
                    </AbstractText>
                </Abstract>
        """,
        "",
    )

    with pytest.raises(ValueError, match="does not contain an abstract"):
        parse_pubmed_article_xml(xml)


def test_parse_article_date_when_journal_issue_date_is_incomplete() -> None:
    xml = VALID_PUBMED_XML.replace("<Day>15</Day>", "")

    article_date = """
                <ArticleDate>
                    <Year>2025</Year>
                    <Month>Feb</Month>
                    <Day>20</Day>
                </ArticleDate>
    """
    xml = xml.replace("</Article>", f"{article_date}</Article>")

    document = parse_pubmed_article_xml(xml)

    assert document.published_date == date(2025, 2, 20)
