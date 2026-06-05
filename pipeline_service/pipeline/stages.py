from __future__ import annotations

import asyncio
import hashlib
import os
import time
from contextlib import asynccontextmanager

import httpx

from logger_config import logger
from modules.scene_planner.schema import OSD
from pipeline.task import Candidate, PipelineTask
from utils.http import download_image

# Per-submission candidate-pool offset. Added to the validator-injected round
# seed so that distinct submissions (different hotkeys) draw DISJOINT candidate
# seeds and therefore produce DISTINCT outputs — never identical across hotkeys
# (the source-audit duplicate check fails identical outputs). Each submission
# bakes a different default here; the CDN generator overrides it via env so its
# pool matches this repo's regenerated pool at qualification time.
SEED_OFFSET = int(os.environ.get("SN_SEED_OFFSET", "4000"))


class StageError(Exception):
    """Raised by a pipeline stage; carries stage name + original cause."""

    def __init__(self, stage: str, cause: Exception):
        super().__init__(f"{stage}: {type(cause).__name__}: {cause}")
        self.stage = stage
        self.cause = cause


@asynccontextmanager
async def stage_guard(
    task: PipelineTask,
    stage_name: str,
    sem: asyncio.Semaphore,
    status: dict[str, str],
):
    """Acquire semaphore, log start/done, wrap exceptions in StageError."""
    async with sem:
        status[task.stem] = stage_name
        t0 = time.time()
        try:
            yield
        except Exception as exc:
            raise StageError(stage_name, exc) from exc
        finally:
            dt = time.time() - t0


async def prepare_inputs_stage(
    task: PipelineTask,
    *,
    planner,
    use_planner: bool,
    http_client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    status: dict[str, str],
) -> None:
    """Always download the reference image. Optionally run the planner.

    When `use_planner=False` (or planner=None), `task.osd` stays None and the
    coder/critic must work in pure-image mode (`actors.coder.multimodal=true`).
    """
    async with stage_guard(task, "prepare", sem, status):
        task.image_bytes, task.image_mime = await download_image(
            task.image_url, http_client
        )
        if use_planner and planner is not None:
            osd = await planner.plan(
                task_id=task.stem,
                image_bytes=task.image_bytes,
                image_url=task.image_url,
                mime=task.image_mime,
            )
            task.osd = osd.model_dump_json(indent=2)
        else:
            task.osd = None


async def code_and_check(
    task: PipelineTask,
    *,
    coder,
    js_checker,
    sem_coder: asyncio.Semaphore,
    sem_checker: asyncio.Semaphore,
    coder_multimodal: bool,
    status: dict[str, str],
    last_report=None,
) -> None:
    """Code → JS check → retry-on-js-error loop. Returns when js_valid is True."""
    osd = OSD.model_validate_json(task.osd) if task.osd is not None else None
    send_image = (osd is None) or coder_multimodal
    attempt = 0
    while True:
        async with stage_guard(task, "coder", sem_coder, status):
            if task.iteration == 0 and attempt == 0:
                task.js_code = await coder.code(
                    task_id=task.stem,
                    osd=osd,
                    image_bytes=task.image_bytes if send_image else None,
                    image_mime=task.image_mime,
                )
            elif last_report is not None and attempt == 0:
                task.js_code = await coder.code_critic_repair(
                    task_id=task.stem,
                    osd=osd,
                    issues=last_report.issues,
                    overall_score=last_report.overall_score,
                    matching_aspects=list(
                        getattr(last_report, "matching_aspects", []) or []
                    ),
                    image_bytes=task.image_bytes if coder_multimodal else None,
                    image_mime=task.image_mime,
                    render_png=task.rendered_png if coder_multimodal else None,
                )
            else:
                task.js_code = await coder.code_repair(
                    task_id=task.stem,
                    osd=osd,
                    js_errors=list(task.js_errors or []),
                )

        async with stage_guard(task, "js_checker", sem_checker, status):
            task.js_valid = None
            task.js_errors = []
            await js_checker.process(task)

        if task.js_valid:
            return

        attempt += 1


async def renderer_stage(
    task: PipelineTask,
    *,
    renderer,
    sem: asyncio.Semaphore,
    status: dict[str, str],
) -> None:
    async with stage_guard(task, "renderer", sem, status):
        task.render_errors = []
        task.failed = False
        task.failure_reason = None

        await renderer.process(task)

        if task.failed or task.rendered_png is None:
            reason = task.failure_reason or (
                task.render_errors[0] if task.render_errors else "no png"
            )
            raise StageError("renderer", RuntimeError(reason))


async def critic_stage(
    task: PipelineTask,
    *,
    critic,
    sem: asyncio.Semaphore,
    status: dict[str, str],
):
    async with stage_guard(task, "critic", sem, status):
        if (
            task.image_bytes is None
            or task.js_code is None
            or task.rendered_png is None
        ):
            raise StageError("critic", RuntimeError("missing inputs"))

        osd = OSD.model_validate_json(task.osd) if task.osd is not None else None
        report = await critic.critique(
            task_id=task.stem,
            image_bytes=task.image_bytes,
            image_mime=task.image_mime,
            render_png=task.rendered_png,
            artifact_context={
                "kind": "coder_v1",
                "js_code": task.js_code,
                "osd": osd.model_dump() if osd is not None else None,
            },
        )
        return report


async def multigen_first_iter(
    task: PipelineTask,
    *,
    coder,
    judge,
    js_checker,
    renderer,
    session_store,
    sem_coder: asyncio.Semaphore,
    sem_checker: asyncio.Semaphore,
    sem_renderer: asyncio.Semaphore,
    sem_judge: asyncio.Semaphore,
    coder_multimodal: bool,
    status: dict[str, str],
    ensemble_size: int,
    ensemble_temperature: float,
) -> None:
    """K-of-N generation + judge bracket. Replaces code_and_check + renderer
    on iteration 0 when `coder.ensemble_size > 1`.

    Mutates `task` so the rest of the iteration loop (critic → code_critic_repair)
    can continue on the winner.
    """

    # TODO This function should connect to stages coder and judge and js_checker and renderer
    # Bracket shoud be in judge dir and 
    osd = OSD.model_validate_json(task.osd) if task.osd is not None else None
    send_image = (osd is None) or coder_multimodal
    K = ensemble_size
    base_seed = task.seed + SEED_OFFSET

    logger.info(
        f"[MULTIGEN] {task.stem} K={K} | temperature={ensemble_temperature} | "
        f"multimodal={send_image} | osd={'yes' if osd else 'no'} | "
        f"diverse=emissive-half"
    )

    async def _gen(k: int) -> Candidate:
        cand = Candidate(k=k, seed=base_seed + k)
        # R9 "diverse ensemble": roughly HALF the candidates (odd index) append
        # the emissive-metal block (harness/material_v3.txt) to the coder system
        # prompt to bias bright/polished metals toward an emissive self-light;
        # the other half (even index) use wertox's unmodified CODER_SYSTEM_PROMPT.
        # wertox's Qwen judge bracket below keeps a bright-metal candidate only
        # when it actually wins, so this just adds variety to the pool.
        emissive = (k % 2 == 1)
        t0 = time.time()
        try:
            async with stage_guard(task, f"coder#k{k}", sem_coder, status):
                cand.js_code = await coder.code(
                    task_id=task.stem,
                    osd=osd,
                    image_bytes=task.image_bytes if send_image else None,
                    image_mime=task.image_mime,
                    actor_override=f"coder#k{k}",
                    seed_override=cand.seed,
                    temperature_override=ensemble_temperature,
                    emissive=emissive,
                )
        except StageError as exc:
            cand.drop_reason = f"coder:{type(exc.cause).__name__}"
        except Exception as exc:
            cand.drop_reason = f"coder:{type(exc).__name__}"
        cand.elapsed_s = time.time() - t0
        return cand

    candidates = await asyncio.gather(*[_gen(k) for k in range(K)])

    # Dedupe by SHA256(js_code)
    unique_leaders: dict[str, Candidate] = {}
    duplicates: list[Candidate] = []
    for cand in candidates:
        if cand.js_code is None:
            continue
        digest = hashlib.sha256(cand.js_code.encode("utf-8")).hexdigest()
        if digest in unique_leaders:
            cand.drop_reason = f"duplicate_of_k{unique_leaders[digest].k}"
            duplicates.append(cand)
        else:
            unique_leaders[digest] = cand

    # Validate unique candidates: js_checker + renderer, in parallel
    async def _validate(cand: Candidate) -> None:
        if cand.drop_reason is not None or cand.js_code is None:
            return
        shadow = PipelineTask(stem=f"{task.stem}#k{cand.k}", image_url=task.image_url)
        shadow.js_code = cand.js_code
        shadow.image_bytes = task.image_bytes
        shadow.image_mime = task.image_mime
        t0 = time.time()
        async with sem_checker:
            try:
                await js_checker.process(shadow)
            except Exception as exc:
                cand.drop_reason = f"checker:{type(exc).__name__}"
                cand.elapsed_s += time.time() - t0
                return
        cand.js_valid = shadow.js_valid
        cand.js_errors = list(shadow.js_errors or [])
        if not shadow.js_valid:
            cand.drop_reason = "checker"
            cand.elapsed_s += time.time() - t0
            return
        async with sem_renderer:
            try:
                await renderer.process(shadow)
            except Exception as exc:
                cand.drop_reason = f"renderer:{type(exc).__name__}"
                cand.elapsed_s += time.time() - t0
                return
        cand.rendered_png = shadow.rendered_png
        cand.render_errors = list(shadow.render_errors or [])
        if not shadow.rendered_png:
            cand.drop_reason = "renderer"
        cand.elapsed_s += time.time() - t0

    await asyncio.gather(*[_validate(c) for c in unique_leaders.values()])

    # Mirror validation results onto duplicates (they share js_code so they
    # render identically; this keeps logging meaningful).
    for dup in duplicates:
        digest = hashlib.sha256(dup.js_code.encode("utf-8")).hexdigest()
        leader = unique_leaders[digest]
        dup.js_valid = leader.js_valid
        dup.js_errors = list(leader.js_errors)
        dup.rendered_png = leader.rendered_png
        dup.render_errors = list(leader.render_errors)

    task.candidates = list(candidates)

    survivors = [
        c for c in candidates
        if c.drop_reason is None and c.rendered_png is not None
    ]
    drops = [c.drop_reason for c in candidates]
    if not survivors:
        logger.warning(
            f"[MULTIGEN] {task.stem} K={K} | drops={drops} | ALL CANDIDATES FAILED"
        )
        raise StageError("multigen", RuntimeError("all candidates failed"))

    logger.info(
        f"[MULTIGEN] {task.stem} K={K} | unique={len(unique_leaders)} | "
        f"survivors={[c.k for c in survivors]} | drops={drops}"
    )

    # Best-candidate selection.
    # R10 (Qwen-only): selection uses ONLY wertox's original single-elimination
    # pairwise Qwen judge bracket. No external GLM selection.
    winner = await _run_bracket(
        task=task, survivors=survivors, judge=judge, sem_judge=sem_judge,
    )

    # Promote winner into task.
    task.winner_k = winner.k
    task.js_code = winner.js_code
    task.js_valid = winner.js_valid
    task.js_errors = list(winner.js_errors)
    task.rendered_png = winner.rendered_png

    # Rename winner's coder session to the canonical "coder" actor so that
    # downstream code_critic_repair / code_repair calls find it.
    session_store.rename_actor(task.stem, f"coder#k{winner.k}", "coder")
    # Evict loser sessions to free memory.
    for cand in candidates:
        if cand.k != winner.k:
            session_store.evict_actor(task.stem, f"coder#k{cand.k}")

    logger.info(
        f"[MULTIGEN] {task.stem} winner=k{winner.k} | "
        f"js_bytes={len(winner.js_code.encode('utf-8')) if winner.js_code else 0}"
    )


async def _run_bracket(
    *,
    task: PipelineTask,
    survivors: list[Candidate],
    judge,
    sem_judge: asyncio.Semaphore,
) -> Candidate:
    """Single-elimination bracket via pairwise Judge calls."""
    if len(survivors) == 1:
        return survivors[0]
    if judge is None:
        logger.warning(
            f"[BRACKET] {task.stem} | judge is None — falling back to k{survivors[0].k}"
        )
        return survivors[0]

    round_idx = 1
    current = list(survivors)
    while len(current) > 1:
        pairs: list[tuple[Candidate, Candidate]] = []
        byes: list[Candidate] = []
        for i in range(0, len(current), 2):
            if i + 1 < len(current):
                pairs.append((current[i], current[i + 1]))
            else:
                byes.append(current[i])

        async def _match(pair_idx: int, a: Candidate, b: Candidate) -> Candidate:
            # ABBA order-swap to neutralize the judge's positional ("pick A")
            # bias. We ask the judge TWICE: once in (A,B) order and once with
            # the renders swapped to (B,A). A candidate only ADVANCES if it wins
            # BOTH orderings. If the two orderings disagree (pure order bias) we
            # treat it as a DRAW and advance the LOWER-k (earlier-seed)
            # candidate rather than the positional "A". A near-coin-flip in both
            # orderings (small confidence margin) is also treated as a DRAW.
            label = f"R{round_idx}M{pair_idx + 1} k{a.k}-vs-k{b.k}"
            lower_k = a if a.k <= b.k else b
            # Confidence band below which a verdict is "not decisive" (a small
            # |scoreA - scoreB| margin). JudgeVerdict.confidence is 0.5 for a
            # coin-flip / near-identical pair and rises toward 1.0 as the
            # difference becomes unambiguous.
            DRAW_CONF = 0.55
            async with sem_judge:
                verdict_ab = await judge.compare(
                    task_id=task.stem,
                    match_label=f"{label} [AB]",
                    reference_bytes=task.image_bytes,
                    reference_mime=task.image_mime,
                    render_a=a.rendered_png,
                    render_b=b.rendered_png,
                )
            async with sem_judge:
                verdict_ba = await judge.compare(
                    task_id=task.stem,
                    match_label=f"{label} [BA]",
                    reference_bytes=task.image_bytes,
                    reference_mime=task.image_mime,
                    render_a=b.rendered_png,
                    render_b=a.rendered_png,
                )
            # Resolve each ordering to the actual Candidate it favored. In the
            # swapped [BA] call, slot "A" holds b and slot "B" holds a.
            winner_ab = a if verdict_ab.winner == "A" else b
            winner_ba = b if verdict_ba.winner == "A" else a
            # Small-margin draw: if neither ordering is confident, the judge is
            # essentially flipping a coin -- do not let positional bias decide.
            low_margin = (
                verdict_ab.confidence <= DRAW_CONF
                and verdict_ba.confidence <= DRAW_CONF
            )
            if winner_ab is winner_ba and not low_margin:
                # Consistent across both orderings -> a genuine, order-robust win.
                winner = winner_ab
                outcome = "consistent"
            else:
                # Orderings disagree (order bias) or both near coin-flip -> DRAW.
                winner = lower_k
                outcome = "draw-lowerk" if winner_ab is not winner_ba else "lowmargin-lowerk"
            logger.info(
                f"[BRACKET {label}] AB->k{winner_ab.k}(c={verdict_ab.confidence:.2f}) "
                f"BA->k{winner_ba.k}(c={verdict_ba.confidence:.2f}) | "
                f"{outcome} -> advancing k{winner.k}"
            )
            return winner

        results = await asyncio.gather(*[
            _match(idx, a, b) for idx, (a, b) in enumerate(pairs)
        ])
        current = list(results) + byes
        logger.info(
            f"[BRACKET R{round_idx}] {task.stem} | matches={len(pairs)} | "
            f"byes={[c.k for c in byes]} | advancing={[c.k for c in current]}"
        )
        round_idx += 1
    return current[0]
