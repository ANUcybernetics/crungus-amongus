"""The crungus CLI: sequential, independently-runnable, idempotent stages."""

import asyncio
from collections import Counter
from datetime import UTC, datetime
from typing import cast

import httpx2
import typer
from loguru import logger

from .config import ASSUMED_COST, COLLECTIONS, MODALITIES, Modality, Settings
from .generator import RunPolicy, plan_work, run_batch
from .logging_setup import setup_logging
from .manifest import load_manifest
from .registry import (
    Registry,
    build_registry,
    fetch_collection_models,
    fetch_model,
    load_curated,
    load_deny_list,
    load_registry,
    save_registry,
)

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    setup_logging(verbose)


@app.command()
def discover(
    refresh_versions: bool = typer.Option(
        False, help="Re-pin already-pinned models to their latest version"
    ),
    no_collection: bool = typer.Option(
        False, help="Skip the collection fetch; curated models only"
    ),
) -> None:
    """Fetch each modality's collection, merge its curated list, pin versions."""
    settings = Settings()
    deny = load_deny_list(settings.deny_list_path)
    existing = load_registry(settings.registry_path)

    headers = {"Authorization": f"Bearer {settings.replicate_api_token}"}
    models = []
    with httpx2.Client(headers=headers, timeout=30.0) as client:
        for modality in MODALITIES:
            curated = load_curated(settings.curated_models_path(modality), modality)
            collection = (
                []
                if no_collection
                else fetch_collection_models(client, COLLECTIONS[modality])
            )
            logger.info("{} collection: {} models", modality, len(collection))
            built = build_registry(
                collection_payloads=collection,
                curated=curated,
                deny=deny,
                existing=existing,
                fetch_legacy=lambda owner, name: fetch_model(client, owner, name),
                refresh_versions=refresh_versions,
                modality=modality,
            )
            models.extend(built.models)
    registry = Registry(fetched_at=datetime.now(tz=UTC), models=models)

    save_registry(registry, settings.registry_path)
    ok = sum(1 for m in registry.models if m.availability == "ok")
    unavailable = [m.ref for m in registry.models if m.availability != "ok"]
    logger.info(
        "registry: {} models pinned, {} unavailable → {}",
        ok,
        len(unavailable),
        settings.registry_path,
    )
    for ref in unavailable:
        logger.warning("unavailable: {}", ref)


@app.command()
def generate(
    models: str = typer.Option(
        None, "--models", help="fnmatch pattern on owner/name or slug"
    ),
    prompt: str = typer.Option(
        None, "--prompt", help="restrict to one prompt slug (e.g. 'crungus')"
    ),
    modality: str = typer.Option(
        None, "--modality", help=f"restrict to one modality {MODALITIES}"
    ),
    concurrency: int = typer.Option(4, help="max in-flight predictions"),
    timeout: float = typer.Option(300.0, help="per-prediction timeout (s)"),
    retries: int = typer.Option(2, help="retries per prediction on transient failure"),
    retry_failed: bool = typer.Option(
        False,
        help="also re-roll predictions previously marked failed_permanent or "
        "nsfw_blocked (both can come out differently on a fresh sample)",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="re-run work the manifest already calls done (for when the inputs "
        "changed but the pinned version did not); overwrites its outputs",
    ),
    max_predictions: int = typer.Option(
        None, "--max-predictions", help="soft cap on predictions this run"
    ),
    assumed_cost: float = typer.Option(
        None,
        "--assumed-cost",
        help="flat per-output estimate for --dry-run; default per modality "
        f"{ASSUMED_COST} (dashboard is billing truth)",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="plan and estimate only"),
) -> None:
    """Run pending predictions (resumable; skips work already done)."""
    settings = Settings()
    registry = load_registry(settings.registry_path)
    if registry is None:
        logger.error("no registry at {} — run discover first", settings.registry_path)
        raise typer.Exit(1)
    if modality is not None and modality not in MODALITIES:
        logger.error("--modality must be one of {}", MODALITIES)
        raise typer.Exit(2)

    items = plan_work(
        registry,
        settings,
        model_pattern=models,
        prompt_filter=prompt,
        modality=cast(Modality | None, modality),
        retry_failed=retry_failed,
        force=force,
    )
    capped = items[:max_predictions] if max_predictions is not None else items
    model_count = len({i.model.ref for i in capped})
    estimate = sum(
        assumed_cost if assumed_cost is not None else ASSUMED_COST[i.model.modality]
        for i in capped
    )
    logger.info(
        "pending: {} predictions across {} models (~${:.2f})",
        len(capped),
        model_count,
        estimate,
    )
    if dry_run or not capped:
        return

    policy = RunPolicy(
        concurrency=concurrency,
        timeout_s=timeout,
        retries=retries,
        retry_failed=retry_failed,
        max_predictions=max_predictions,
    )
    counts = asyncio.run(run_batch(items, settings, policy))
    logger.info("run complete: {}", dict(counts))


@app.command()
def mesh(
    retry_failed: bool = typer.Option(
        False, help="also resubmit images whose Meshy task failed"
    ),
    max_meshes: int = typer.Option(
        None, "--max-meshes", help="cap on new Meshy tasks this run"
    ),
    concurrency: int = typer.Option(4, help="max tasks in flight"),
    timeout: float = typer.Option(
        1200.0, help="per-task polling deadline (s); an unfinished task resumes later"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="plan and estimate only"),
) -> None:
    """Turn the images in data/mesh-queue.toml into meshes with Meshy (spends credits)."""
    from .mesher import (
        ASSUMED_CREDITS,
        POLL_INTERVAL_S,
        MeshyClient,
        plan_meshes,
        run_meshes,
    )

    settings = Settings()
    jobs = plan_meshes(settings, retry_failed=retry_failed)
    resumes = [j for j in jobs if j.task_id is not None]
    fresh = [j for j in jobs if j.task_id is None]
    if max_meshes is not None:
        fresh = fresh[:max_meshes]
    logger.info(
        "pending: {} new meshes (~{} credits), {} tasks to resume",
        len(fresh),
        len(fresh) * ASSUMED_CREDITS,
        len(resumes),
    )
    jobs = resumes + fresh
    if dry_run or not jobs:
        return
    if not settings.meshy_api_key:
        logger.error("MESHY_API_KEY not set (mise.toml lists the file it comes from)")
        raise typer.Exit(1)

    async def run() -> dict[str, int]:
        async with httpx2.AsyncClient(timeout=120.0, follow_redirects=True) as http:
            client = MeshyClient(http, settings.meshy_api_key or "", POLL_INTERVAL_S)
            return await run_meshes(
                jobs, settings, client, concurrency=concurrency, timeout_s=timeout
            )

    logger.info("mesh run complete: {}", asyncio.run(run()))


@app.command()
def optimize(
    force: bool = typer.Option(False, help="re-encode even if up to date"),
) -> None:
    """Encode originals (images → AVIF, audio → Opus + AAC, meshes → compressed GLB)."""
    from .optimizer import optimize_all

    optimize_all(Settings(), force=force)


@app.command()
def analyze() -> None:
    """CLIP embeddings → crungus-ness scores + UMAP atlas coords."""
    from .analyzer import run_analysis

    run_analysis(Settings())


@app.command()
def sync(
    force: bool = typer.Option(False, help="re-upload everything"),
) -> None:
    """Upload the optimized, derived and mesh trees to the Tigris bucket."""
    from .bucket_sync import sync_optimized

    sync_optimized(Settings(), force=force)


@app.command()
def sprite() -> None:
    """Compose the atlas sprite sheet from the optimized images."""
    from .sprite import build_sprite

    build_sprite(Settings())


@app.command()
def eigen(
    space: str = typer.Option(
        "pixels", "--space", help="pixels (eigenfaces-style) or clip (semantic)"
    ),
) -> None:
    """PCA over the images → eigencrungi basis + coefficients."""
    settings = Settings()
    if space == "pixels":
        from .eigen import build_eigen

        build_eigen(settings)
    elif space == "clip":
        from .eigen_clip import build_clip_eigen

        build_clip_eigen(settings)
    else:
        logger.error("--space must be 'pixels' or 'clip'")
        raise typer.Exit(2)


@app.command()
def render(
    force: bool = typer.Option(False, help="re-render frames that already exist"),
) -> None:
    """Render the semantic eigencrungi's filmstrips with Kandinsky 2.2."""
    from .kandinsky import render_filmstrips

    render_filmstrips(Settings(), force=force)


@app.command()
def publish(
    out: str = typer.Option(None, "--out", help="output path for models.json"),
) -> None:
    """Assemble the site data contract from registry + manifest + analysis."""
    from pathlib import Path

    from .site_export import SITE_DATA_PATH, export_site_data

    settings = Settings()
    registry = load_registry(settings.registry_path)
    if registry is None:
        logger.error("no registry — run discover first")
        raise typer.Exit(1)
    export_site_data(registry, settings, Path(out) if out else SITE_DATA_PATH)


@app.command()
def status(
    models: str = typer.Option(None, "--models", help="fnmatch pattern filter"),
) -> None:
    """Progress and spend summary from the manifest."""
    settings = Settings()
    entries = list(load_manifest(settings.manifest_path).values())
    if models:
        import fnmatch

        entries = [e for e in entries if fnmatch.fnmatch(f"{e.owner}/{e.name}", models)]
    by_status = Counter(e.status for e in entries)
    billed = sum(e.predict_time_s or 0 for e in entries if e.status == "succeeded")
    logger.info("manifest: {} entries {}", len(entries), dict(by_status))
    logger.info("billed predict time: {:.0f}s (queue time excluded)", billed)
    per_model: Counter[str] = Counter()
    for e in entries:
        if e.status != "succeeded":
            per_model[f"{e.owner}/{e.name}"] += 1
    for ref, n in per_model.most_common(15):
        logger.info("incomplete: {} ({} non-succeeded)", ref, n)
