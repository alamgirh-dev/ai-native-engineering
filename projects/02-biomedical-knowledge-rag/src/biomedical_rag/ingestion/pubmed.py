"""PubMed article retrieval through the NCBI E-utilities API."""

import httpx

PUBMED_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


async def fetch_pubmed_article_xml(
    pmid: str,
    client: httpx.AsyncClient,
) -> str:
    """Fetch the raw PubMed XML for a single PMID."""

    normalized_pmid = pmid.strip()

    if not normalized_pmid or not normalized_pmid.isdigit():
        raise ValueError("PMID must contain only numeric characters.")

    response = await client.get(
        PUBMED_EFETCH_URL,
        params={
            "db": "pubmed",
            "id": normalized_pmid,
            "retmode": "xml",
        },
    )
    response.raise_for_status()

    xml_content = response.text.strip()

    if not xml_content:
        raise ValueError(f"PubMed returned an empty response for PMID {normalized_pmid}.")

    return xml_content
