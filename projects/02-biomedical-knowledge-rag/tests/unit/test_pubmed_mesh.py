"""Tests for extracting MeSH headings from PubMed XML."""

from biomedical_rag.parsing.pubmed_xml import parse_pubmed_article_xml


def test_parse_pubmed_article_xml_extracts_mesh_headings() -> None:
    xml_content = """
    <PubmedArticleSet>
        <PubmedArticle>
            <MedlineCitation>
                <PMID>12345678</PMID>
                <Article>
                    <Journal>
                        <Title>Test Journal</Title>
                    </Journal>
                    <ArticleTitle>Test biomedical article</ArticleTitle>
                    <Abstract>
                        <AbstractText>Test abstract content.</AbstractText>
                    </Abstract>
                    <PublicationTypeList>
                        <PublicationType>Journal Article</PublicationType>
                    </PublicationTypeList>
                </Article>
                <MeshHeadingList>
                    <MeshHeading>
                        <DescriptorName UI="D001281">Atrial Fibrillation</DescriptorName>
                    </MeshHeading>
                    <MeshHeading>
                        <DescriptorName UI="D000544">Anticoagulants</DescriptorName>
                        <QualifierName UI="Q000627">therapeutic use</QualifierName>
                    </MeshHeading>
                </MeshHeadingList>
            </MedlineCitation>
        </PubmedArticle>
    </PubmedArticleSet>
    """

    document = parse_pubmed_article_xml(xml_content)

    assert document.metadata["mesh_headings"] == ("Atrial Fibrillation; Anticoagulants")
    assert document.metadata["mesh_qualifiers"] == "therapeutic use"
