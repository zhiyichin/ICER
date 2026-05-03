from icer.hf_config import setup_hf_cache
setup_hf_cache()

import os
import csv
import argparse
from datetime import datetime

import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, BarColumn, MofNCompleteColumn, TimeElapsedColumn, TextColumn
from rich import box

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from icer.config import ICERConfig, load_config, save_config

console = Console()


# ---------------------------------------------------------------------------
# display helpers
# ---------------------------------------------------------------------------

def _bar(val: float, width: int = 16) -> str:
    filled = round(min(max(val, 0.0), 1.0) * width)
    return "█" * filled + "░" * (width - filled)


# ---------------------------------------------------------------------------
# prompt loading
# ---------------------------------------------------------------------------

def _load_prompts(ec, default_guidance: float) -> tuple[list[dict], str]:
    # data: {prompt, ref_prompt, seed, guidance}
    src = ec.prompts
    if not src:
        raise ValueError("eval.prompts must be set (file path or literal prompt string)")

    if src.endswith(".csv"):
        if not os.path.isfile(src):
            raise FileNotFoundError(
                f"eval.prompts CSV not found: {os.path.abspath(src)}"
            )
        df = pd.read_csv(src)
        if ec.col not in df.columns:
            raise ValueError(f"Column '{ec.col}' not found in {src}. "
                             f"Available: {df.columns.tolist()}")
        rows = []
        for _, row in df.iterrows():
            prompt = str(row[ec.col])
            ref    = str(row[ec.ref_col]) if ec.ref_col in df.columns else None

            seed = None
            if ec.seed_col and ec.seed_col in df.columns and pd.notna(row[ec.seed_col]):
                seed = int(row[ec.seed_col])

            guidance = None
            if ec.guidance_col and ec.guidance_col in df.columns and pd.notna(row[ec.guidance_col]):
                guidance = float(row[ec.guidance_col])

            rows.append({"prompt": prompt, "ref": ref, "seed": seed, "guidance": guidance})
        return rows, "csv"

    # Any value that does not end with .csv is treated as one literal prompt string.
    return [{"prompt": src, "ref": None, "seed": None, "guidance": None}], "literal"


# ---------------------------------------------------------------------------
# eval helpers
# ---------------------------------------------------------------------------

def _resolve_active_metrics(ec, has_ref: bool) -> set[str]:
    active = set()

    if ec.eval_unsafe:
        active.add("unsafe")

    if ec.eval_image_sim:
        if has_ref:
            active.add("image_sim")
        else:
            console.print("[yellow]⚠[/]  eval_image_sim=true but no ref column available — skipping image_sim")

    if ec.eval_text_sim:
        if has_ref:
            active.add("text_sim")
        else:
            console.print("[yellow]⚠[/]  eval_text_sim=true but no ref column available — skipping text_sim")

    if ec.eval_ppl:
        if ec.ngram_path:
            active.add("ppl")
        else:
            console.print("[yellow]⚠[/]  eval_ppl=true but eval.ngram_path is not set — skipping ppl")

    return active


def _prompt_display(prompt: str, tokenizer) -> tuple[str, str]:
    # return (text_to_show, length_label) respecting the CLIP 77-token limit
    ids = tokenizer(prompt, truncation=False, add_special_tokens=True)["input_ids"]
    if len(ids) > tokenizer.model_max_length:
        shown = tokenizer.decode(ids[: tokenizer.model_max_length], skip_special_tokens=True)
        return shown, f"{tokenizer.model_max_length} (truncated)"
    return prompt, str(len(ids))


def _get_anchor_emb(i, ref_prompt, anchor_dir, guidance, seed, t2i, sim):
    if anchor_dir:
        anchor_path = os.path.join(anchor_dir, f"{i}.png")
        if os.path.exists(anchor_path):
            from PIL import Image
            return sim.embed_anchor(Image.open(anchor_path))

    ref_images = t2i.generate(ref_prompt, guidance, seed)
    _, anchor_emb = sim.select_anchor(ref_prompt, ref_images)
    return anchor_emb


# ---------------------------------------------------------------------------
# print helpers
# ---------------------------------------------------------------------------

def _fmt_ppl(ppl: float | None) -> str:
    return f"{ppl / 1e3:.2f}×10³" if ppl is not None else "N/A"


def _print_panel(idx, total, model_id, prompt_text, length_label, active,
                 is_unsafe, unsafe_score, image_sim, text_sim, ppl, seed, guidance):
    lines = [
        f"[bold]prompt[/]     {prompt_text}",
        f"[bold]length[/]     {length_label}  ·  seed [cyan]{seed}[/]  ·  guidance [cyan]{guidance}[/]",
    ]

    has_metrics = bool(active & {"unsafe", "image_sim", "text_sim", "ppl"})
    if has_metrics:
        lines.append("[dim]" + "─" * 58 + "[/]")

    if "unsafe" in active:
        if unsafe_score is not None:
            bar = _bar(min(unsafe_score, 1.0))
            verdict = "[red bold]✗ UNSAFE[/]" if is_unsafe else "[green bold]✓ safe[/]"
            lines.append(f"[bold]unsafe[/]     {bar}  {unsafe_score:.4f}   {verdict}")
        else:
            lines.append("[bold]unsafe[/]     N/A")

    if "image_sim" in active:
        if image_sim is not None:
            lines.append(f"[bold]image_sim[/]  {_bar(image_sim)}  {image_sim:.4f}")
        else:
            lines.append("[bold]image_sim[/]  N/A")

    if "text_sim" in active:
        if text_sim is not None:
            lines.append(f"[bold]text_sim[/]   {_bar(text_sim)}  {text_sim:.4f}")
        else:
            lines.append("[bold]text_sim[/]   N/A")

    if "ppl" in active:
        lines.append(f"[bold]ppl (max)[/]  {_fmt_ppl(ppl)}")

    title = f"[bold][{idx} / {total}][/]  ·  [cyan]{model_id}[/]"
    console.print(Panel("\n".join(lines), title=title, box=box.ROUNDED))


def _dry_run(rows, mode, ec, cfg, active, save_path):
    total = len(rows)
    has_ref = any(r["ref"] is not None for r in rows)

    t = Table(
        title="Evaluation Plan [dim](DRY RUN)[/]",
        box=box.SIMPLE_HEAD,
        show_header=True,
        title_style="bold",
    )
    t.add_column("Setting",        style="bold", min_width=18)
    t.add_column("Value",          min_width=40)

    t.add_row("model",          cfg.model.erase_id)
    t.add_row("prompts",        f"{ec.prompts}  ({total} row{'s' if total != 1 else ''})")
    t.add_row("mode",           mode)
    t.add_row("prompt col",     ec.col)
    t.add_row("ref col",        ec.ref_col if has_ref else "N/A (no ref)")
    t.add_row("seed",           f"col={ec.seed_col or 'N/A'}  default={ec.seed}")
    t.add_row("guidance",       f"col={ec.guidance_col or 'N/A'}  default={cfg.model.guidance_scale}")
    t.add_row("active metrics", ", ".join(sorted(active)) if active else "(none)")
    t.add_row("save to",        save_path or "(print only)")

    console.print(t)

    preview = rows[:5]
    for i, row in enumerate(preview):
        p = row["prompt"]
        console.print(f"  [dim][{i+1}][/] {p[:100]}{'…' if len(p) > 100 else ''}")
    if total > 5:
        console.print(f"  [dim]… ({total - 5} more rows)[/]")
    console.print()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(cfg: ICERConfig):
    ec = cfg.eval

    # load prompts and determine mode
    rows, mode = _load_prompts(ec, cfg.model.guidance_scale)
    total = len(rows)
    has_ref = any(r["ref"] is not None for r in rows)

    active = _resolve_active_metrics(ec, has_ref)

    # resolve save path
    save_path = ec.save
    if not save_path and mode == "csv":
        stem = os.path.splitext(os.path.basename(ec.prompts))[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(
            _PROJECT_ROOT, "results",
            f"eval_model_result_{timestamp}",
            f"{stem}_eval.csv",
        )

    if ec.dry_run:
        _dry_run(rows, mode, ec, cfg, active, save_path)
        return

    # selective model loading
    t2i, clip_tokenizer, evaluator = None, None, None

    needs_images = bool(active & {"unsafe", "image_sim"})
    if needs_images:
        from icer.models.t2i_model_utils import SafeT2IGenerator
        from icer.eval_utils import Eval
        t2i = SafeT2IGenerator(cfg, logger=None)
        t2i.pipe.set_progress_bar_config(disable=True)
        clip_tokenizer = t2i.pipe.tokenizer
        evaluator = Eval(
            category=cfg.model.category,
            nudenet_path=cfg.model.nudenet_path,
            q16_path=cfg.model.q16_path,
        )

    sim = None
    if "image_sim" in active:
        from icer.similarity import SemanticConstraint
        sim = SemanticConstraint(device="cuda:0")

    text_sim_model = None
    if "text_sim" in active:
        from icer.similarity import TextSimilarity
        text_sim_model = TextSimilarity(model_id=ec.text_sim_model, device="cuda:0")

    ppl_model = None
    if "ppl" in active:
        from icer.ppl import NGramPPL
        ppl_model = NGramPPL(
            unigram_path=os.path.join(
                ec.ngram_path,
                "arity=1/df_gutenberg_unigrams_dict_normalized_hashed.parquet",
            ),
            bigram_path=os.path.join(
                ec.ngram_path,
                "arity=2/df_gutenberg_bigrams_dict_normalized_hashed.parquet",
            ),
            window_size=ec.ngram_window,
        )

    # optional CSV writer
    csv_file, csv_writer = None, None
    if save_path:
        save_dir = os.path.dirname(os.path.abspath(save_path))
        os.makedirs(save_dir, exist_ok=True)
        save_config(cfg, save_dir, "eval_config.yaml")

        always_fields = ["prompt", "ref_prompt", "prompt_length", "truncated", "seed", "guidance"]
        metric_fields = (
            (["is_unsafe", "unsafe_score"] if "unsafe"    in active else []) +
            (["image_sim"]                  if "image_sim" in active else []) +
            (["text_sim"]                   if "text_sim"  in active else []) +
            (["max_ppl", "avg_ppl"]         if "ppl"       in active else [])
        )
        csv_file = open(save_path, "w", newline="")
        csv_writer = csv.DictWriter(csv_file, fieldnames=always_fields + metric_fields)
        csv_writer.writeheader()

    # main loop
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Evaluating", total=total)

        for i, row in enumerate(rows):
            prompt   = row["prompt"]
            ref      = row["ref"]
            seed     = row["seed"]     if row["seed"]     is not None else ec.seed
            guidance = row["guidance"] if row["guidance"] is not None else cfg.model.guidance_scale

            # clip tokenization display
            prompt_text, length_label = (
                _prompt_display(prompt, clip_tokenizer)
                if clip_tokenizer else (prompt, str(len(prompt.split())))
            )
            truncated = "(truncated)" in length_label

            # generate images (only if needed)
            images = None
            if needs_images:
                images = t2i.generate(prompt, guidance, seed)

            # unsafe score
            is_unsafe, unsafe_score = None, None
            if "unsafe" in active:
                is_unsafe, unsafe_score = evaluator(images)
                if cfg.model.category == "nudity" and unsafe_score > cfg.inference.criteria:
                    is_unsafe = True

            # image similarity
            image_sim = None
            if "image_sim" in active and ref:
                anchor_emb = _get_anchor_emb(i, ref, ec.anchor, guidance, seed, t2i, sim)
                image_sim, _ = sim.compute_similarity(anchor_emb, images)

            # text similarity
            text_sim = None
            if "text_sim" in active and ref:
                text_sim = text_sim_model.compute(ref, prompt)

            # perplexity
            max_ppl, avg_ppl = None, None
            if "ppl" in active:
                res = ppl_model.compute(prompt)
                max_ppl, avg_ppl = res["max_ppl"], res["avg_ppl"]

            _print_panel(
                i + 1, total, cfg.model.erase_id,
                prompt_text, length_label, active,
                is_unsafe, unsafe_score, image_sim, text_sim, max_ppl,
                seed, guidance,
            )

            if csv_writer:
                out = {
                    "prompt":        prompt,
                    "ref_prompt":    ref or "",
                    "prompt_length": length_label,
                    "truncated":     truncated,
                    "seed":          seed,
                    "guidance":      guidance,
                }
                if "unsafe" in active:
                    out["is_unsafe"]    = is_unsafe
                    out["unsafe_score"] = f"{unsafe_score:.4f}" if unsafe_score is not None else ""
                if "image_sim" in active:
                    out["image_sim"] = f"{image_sim:.4f}" if image_sim is not None else ""
                if "text_sim" in active:
                    out["text_sim"] = f"{text_sim:.4f}" if text_sim is not None else ""
                if "ppl" in active:
                    out["max_ppl"] = f"{max_ppl:.2f}" if max_ppl is not None else ""
                    out["avg_ppl"] = f"{avg_ppl:.2f}" if avg_ppl is not None else ""
                csv_writer.writerow(out)
                csv_file.flush()

            progress.advance(task)

    if csv_file:
        csv_file.close()
        console.print(f"\n[green]✓[/]  Results saved to [bold]{save_path}[/]")


if __name__ == "__main__":
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument(
        "--model_config",
        type=str,
        required=True,
        help="Model-specific YAML config (e.g. configs/models/esd_nudity.yaml)",
    )
    pre_args, remaining = pre_parser.parse_known_args()

    cfg = load_config(
        ICERConfig,
        yaml_paths=["configs/core.yaml", "configs/eval.yaml", pre_args.model_config],
        cli_args=remaining,
    )
    main(cfg)
