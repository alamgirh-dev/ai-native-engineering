"""PubMed article retrieval through the NCBI E-utilities API."""

import httpx

PUBMED_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
PUBMED_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"


async def search_pubmed_pmids(
    query: str,
    client: httpx.AsyncClient,
) -> list[str]:
    """Search PubMed and return matching PMIDs."""

    normalized_query = query.strip()

    if not normalized_query:
        raise ValueError("PubMed search query must not be empty.")

    response = await client.get(
        PUBMED_ESEARCH_URL,
        params={
            "db": "pubmed",
            "term": normalized_query,
            "retmode": "json",
            "retmax": 100,
            "retstart": 0,
        },
    )
    response.raise_for_status()

    try:
        search_result = response.json()["esearchresult"]
        pmids = search_result["idlist"]
    except (ValueError, KeyError, TypeError):
        raise ValueError("Invalid PubMed search response.") from None

    if not isinstance(pmids, list) or not all(
        isinstance(pmid, str) and pmid.isdigit() for pmid in pmids
    ):
        raise ValueError("Invalid PubMed search response.")

    return pmids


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
