# Design notes

Short explanations of the decisions that are not obvious from the code.

## Why two graph stores

`GraphStore` is a Protocol with two implementations. `MemoryStore` keeps the
whole working subgraph in dictionaries; `Neo4jStore` issues Cypher.

This was not only convenience. It buys three things:

1. **A fresh clone answers questions immediately.** No Docker, no credentials.
2. **CI needs no services**, so the suite runs in seconds on every push.
3. **A differential test.** `test_traversal_matches_the_memory_store` asserts
   the two stores return the same answer for the same question. A mistake in a
   Cypher query becomes a test failure rather than a silent wrong answer.

The cost is that every traversal is written twice. That is acceptable for six
templates and would not be for sixty.

## Why not text-to-Cypher

Letting a model write the query is more flexible and much harder to trust: an
unbounded pattern can scan the whole graph, and an invented relationship type
fails in ways that look like "no results" rather than like an error. The
templates here are bounded by construction and the planner reports which one it
chose, so a wrong answer can be traced to a routing decision.

The honest trade-off is coverage, which is why the evaluation reports intent
accuracy separately from retrieval quality.

## Why reciprocal rank fusion

The three document channels return scores that cannot be compared: cosine
similarity in [-1, 1], Lucene's unbounded TF-IDF score, and an integer mention
count. Normalising them requires assumptions about their distributions that do
not hold. RRF uses only the ranks, which is the point: a document found by two
channels beats one found by a single channel, regardless of scale.

## Why an out-of-vocabulary gate

Fuzzy matching cannot abstain. Given "Flobbernaut Signalling pathway" it will
return the closest real pathway with a respectable score, because *signalling*
is a real and common word. Raising the similarity threshold does not fix this;
it only breaks legitimate loose matches like "Nicotinate and nicotinamide
metabolism" → "Nicotinate metabolism".

The signal that actually separates the two cases is different: *Flobbernaut*
appears in no entity name anywhere in the graph. `unknown_tokens` checks for
content words outside the graph's whole vocabulary, which took abstention
accuracy from 50% to 100% on the evaluation set without costing any anchor
accuracy.

## Why the extractive generator is the default

It cannot hallucinate, so it is the baseline any generative answer must beat.
Having it in the same interface as the Ollama client means the evaluation can
run both and attribute any drop in groundedness to the model rather than to the
retrieval. It also means the service degrades to something useful when no model
is installed, instead of failing.

## Why documents are embedded, not chunked further

Abstracts are already short, usually 150-300 words, so chunking them would cut
relations across sentence boundaries and gain nothing. The `Document.id` carries
a `#0` suffix so chunking can be added later without a schema change.
