"""Minimal NCBI E-utilities client for PubMed titles and abstracts.

PubMed records are not redistributed with this project; they are fetched on the
machine that runs it.  NCBI asks for a contact email and allows three requests
per second without an API key, ten with one, so both are configurable and the
client paces itself.

Docs: https://www.ncbi.nlm.nih.gov/books/NBK25499/
"""

from __future__ import annotations

import logging
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import httpx

from biograph.models import Document

log = logging.getLogger(__name__)

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL = "biograph"


@dataclass
class PubMedClient:
    """Thin, polite wrapper around esearch and efetch."""

    email: str = ""
    api_key: str = ""
    timeout: float = 60.0
    _last_call: float = 0.0

    @property
    def min_interval(self) -> float:
        return 0.11 if self.api_key else 0.34

    def _pace(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def _params(self, **extra: str | int) -> dict[str, str]:
        params: dict[str, str] = {"tool": TOOL, "db": "pubmed"}
        if self.email:
            params["email"] = self.email
        if self.api_key:
            params["api_key"] = self.api_key
        params.update({key: str(value) for key, value in extra.items()})
        return params

    def search(self, term: str, retmax: int = 20) -> list[str]:
        """PMIDs for a query, most relevant first."""
        self._pace()
        response = httpx.get(f"{BASE}/esearch.fcgi", timeout=self.timeout,
                             params=self._params(term=term, retmax=retmax, retmode="json"))
        response.raise_for_status()
        return list(response.json().get("esearchresult", {}).get("idlist", []))

    def fetch(self, pmids: list[str]) -> list[Document]:
        """Title and abstract for each PMID (one request per batch of 200)."""
        documents: list[Document] = []
        for start in range(0, len(pmids), 200):
            batch = pmids[start:start + 200]
            self._pace()
            response = httpx.get(f"{BASE}/efetch.fcgi", timeout=self.timeout,
                                 params=self._params(id=",".join(batch), retmode="xml"))
            response.raise_for_status()
            documents.extend(parse_pubmed_xml(response.text))
        return documents


def parse_pubmed_xml(xml_text: str) -> list[Document]:
    """Turn an efetch XML payload into `Document` objects.

    Abstracts are often split into labelled sections (BACKGROUND, METHODS, ...);
    those are joined back together in order.
    """
    root = ET.fromstring(xml_text)
    documents: list[Document] = []

    for article in root.iter("PubmedArticle"):
        pmid_el = article.find(".//PMID")
        if pmid_el is None or not (pmid_el.text or "").strip():
            continue
        pmid = pmid_el.text.strip()

        title = "".join(article.find(".//ArticleTitle").itertext()).strip() \
            if article.find(".//ArticleTitle") is not None else ""

        parts: list[str] = []
        for chunk in article.iter("AbstractText"):
            label = (chunk.get("Label") or "").strip()
            body = "".join(chunk.itertext()).strip()
            if body:
                parts.append(f"{label}: {body}" if label else body)
        abstract = " ".join(parts)
        if not abstract:
            continue  # nothing to retrieve over

        journal_el = article.find(".//Journal/ISOAbbreviation")
        if journal_el is None:
            journal_el = article.find(".//Journal/Title")
        year_el = article.find(".//JournalIssue/PubDate/Year")
        if year_el is None:
            year_el = article.find(".//JournalIssue/PubDate/MedlineDate")

        documents.append(Document(
            id=f"PMID:{pmid}#0",
            pmid=pmid,
            title=title,
            text=abstract,
            journal=(journal_el.text or "").strip() if journal_el is not None else "",
            year=((year_el.text or "")[:4]).strip() if year_el is not None else "",
        ))

    return documents


def build_queries(names: list[str], extra_terms: str = "") -> list[str]:
    """One PubMed query per entity name, restricted to records with an abstract."""
    suffix = f" AND {extra_terms}" if extra_terms else ""
    return [f'"{name}"[Title/Abstract] AND hasabstract{suffix}' for name in names]
