"""Command line interface: `biograph <command>`."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from biograph.config import get_settings

app = typer.Typer(add_completion=False, help="Biomedical GraphRAG service.")
console = Console()


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


@app.command("build-dataset")
def build_dataset(
    force: bool = typer.Option(False, help="Re-download even if the files are present."),
    full: bool = typer.Option(False, help="Keep all 24 Hetionet edge types, not just the 8 used."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Download Hetionet and prepare the working subgraph."""
    _setup_logging(verbose)
    from biograph.data.hetionet import build_subgraph, download, write_subgraph

    settings = get_settings()
    settings.ensure_dirs()
    nodes_path, edges_path = download(settings.raw_dir, force=force)
    keep = None if full else None  # None means "the eight types in schema.METAEDGES"
    nodes, edges, stats = build_subgraph(nodes_path, edges_path, keep_metaedges=keep)
    write_subgraph(nodes, edges, settings.processed_dir)
    console.print(stats.render())
    console.print(f"\n[green]Wrote the prepared dataset to {settings.processed_dir}[/green]")


@app.command()
def ingest(
    entities: int = typer.Option(40, help="How many entities to fetch literature for."),
    per_entity: int = typer.Option(10, help="Abstracts per entity."),
    pubmed: bool = typer.Option(True, help="Fetch PubMed abstracts (needs network access)."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Load the graph into the configured store and index the literature."""
    _setup_logging(verbose)
    from biograph.data.hetionet import load_subgraph
    from biograph.pipeline import build_store, ingest_literature, push_to_neo4j

    settings = get_settings()
    settings.ensure_dirs()
    nodes, edges = load_subgraph(settings.processed_dir)

    if settings.store == "neo4j":
        push_to_neo4j(settings, nodes, edges)

    store = build_store(settings, nodes, edges)
    if pubmed:
        count = ingest_literature(settings, nodes, store,
                                  entity_limit=entities, per_entity=per_entity)
        console.print(f"[green]Indexed {count} abstracts[/green]")
    else:
        console.print("[yellow]Skipped PubMed ingestion[/yellow]")
    store.close()


@app.command()
def stats(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    """Show what is currently in the store."""
    _setup_logging(verbose)
    from biograph.pipeline import build_services

    services = build_services()
    store_stats = services.store.stats()
    table = Table(title=f"store = {services.settings.store}")
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("nodes", f"{store_stats.nodes:,}")
    table.add_row("edges", f"{store_stats.edges:,}")
    table.add_row("documents", f"{store_stats.documents:,}")
    for kind, count in sorted(store_stats.nodes_by_kind.items()):
        table.add_row(f"  {kind}", f"{count:,}")
    for rel, count in sorted(store_stats.edges_by_type.items()):
        table.add_row(f"  {rel}", f"{count:,}")
    console.print(table)
    services.close()


@app.command()
def ask(
    question: str = typer.Argument(..., help="The question to answer."),
    show_evidence: bool = typer.Option(True, "--evidence/--no-evidence"),
    as_json: bool = typer.Option(False, "--json", help="Print the full answer as JSON."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Ask one question."""
    _setup_logging(verbose)
    from biograph.pipeline import build_services

    services = build_services()
    answer = services.builder.build(services.retriever.retrieve(question))

    if as_json:
        console.print_json(answer.model_dump_json())
    else:
        console.print(f"\n[bold]{answer.question}[/bold]\n")
        console.print(answer.answer)
        console.print(
            f"\n[dim]intent={answer.intent} generator={answer.generator} "
            f"{answer.elapsed_ms} ms | citations valid "
            f"{answer.audit.citation_validity:.0%} | grounded sentences "
            f"{answer.audit.grounded_fraction:.0%}[/dim]"
        )
        if show_evidence and answer.evidence:
            table = Table(title="evidence")
            table.add_column("ref")
            table.add_column("kind")
            table.add_column("detail")
            for item in answer.evidence[:12]:
                table.add_row(item.citation, item.kind, item.text[:88])
            console.print(table)
    services.close()


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000),
    reload: bool = typer.Option(False),
) -> None:
    """Run the web service."""
    import uvicorn

    uvicorn.run("biograph.api.main:app", host=host, port=port, reload=reload)


@app.command("eval")
def run_eval(
    out: Path = typer.Option(Path("reports/eval.json"), help="Where to write the report."),
    questions: int = typer.Option(60, help="How many generated questions to use."),
    seed: int = typer.Option(7),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run the evaluation suite and write a report."""
    _setup_logging(verbose)
    from biograph.eval.run_eval import evaluate, render_report
    from biograph.pipeline import build_services

    services = build_services()
    report = evaluate(services, n_questions=questions, seed=seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    console.print(render_report(report))
    console.print(f"\n[green]Wrote {out}[/green]")
    services.close()


if __name__ == "__main__":  # pragma: no cover
    app()
