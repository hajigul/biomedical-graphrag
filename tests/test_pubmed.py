from biograph.data.pubmed import PubMedClient, build_queries, parse_pubmed_xml

XML = """<PubmedArticleSet>
<PubmedArticle><MedlineCitation><PMID>111</PMID><Article>
  <ArticleTitle>Aspirin and <i>PTGS1</i></ArticleTitle>
  <Abstract>
    <AbstractText Label="BACKGROUND">Aspirin blocks PTGS1.</AbstractText>
    <AbstractText Label="RESULTS">Irreversibly.</AbstractText>
  </Abstract>
  <Journal><ISOAbbreviation>J Test</ISOAbbreviation>
    <JournalIssue><PubDate><Year>2001</Year></PubDate></JournalIssue></Journal>
</Article></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>222</PMID><Article>
  <ArticleTitle>No abstract here</ArticleTitle>
</Article></MedlineCitation></PubmedArticle>
</PubmedArticleSet>"""


def test_parses_title_journal_and_year():
    document = parse_pubmed_xml(XML)[0]
    assert document.pmid == "111"
    assert document.title == "Aspirin and PTGS1"  # inline markup flattened
    assert document.journal == "J Test"
    assert document.year == "2001"


def test_labelled_abstract_sections_are_joined_in_order():
    document = parse_pubmed_xml(XML)[0]
    assert document.text == "BACKGROUND: Aspirin blocks PTGS1. RESULTS: Irreversibly."


def test_records_without_an_abstract_are_dropped():
    assert [d.pmid for d in parse_pubmed_xml(XML)] == ["111"]


def test_empty_payload_is_handled():
    assert parse_pubmed_xml("<PubmedArticleSet></PubmedArticleSet>") == []


def test_query_requires_an_abstract():
    assert build_queries(["TCA Cycle"])[0] == '"TCA Cycle"[Title/Abstract] AND hasabstract'


def test_rate_limit_depends_on_the_api_key():
    assert PubMedClient().min_interval > PubMedClient(api_key="x").min_interval
