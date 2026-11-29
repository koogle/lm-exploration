"""Charts for the Malama model card, from its results file.

Run from training/:
    uv run --extra research python -m publication.malama_charts \
        --results artifacts/malama/results.json --output artifacts/malama/charts

`--results` is the release's `results.json` (kept beside the card on Hugging Face): one
section per protocol, each a list of models with `name`, `params` (billions), `ours` and
that protocol's scores. Writes one PNG per chart; Malama is drawn in warm terracotta and
reference models in cool slate, with each point or bar labelled by name. The HumanEval and
MBPP rankings show the plain-completion models and, in a soft shade, Malama's chat models
with their chat-protocol scores.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OURS = "#d95f2b"
OURS_SOFT = "#f2b291"
OTHER = "#94a3b8"
INK = "#0f172a"
LABEL = "#334155"
MUTED = "#64748b"
GRID = "#e2e8f0"
FAMILY_COLORS = {
    "Malama": OURS,
    "Qwen": "#2563eb",
    "MobileLLM": "#0d9488",
    "Gemma": "#7c3aed",
    "OLMo": "#db2777",
    "LFM": "#d97706",
    "SmolLM": "#65a30d",
}
# Lines of the RL-step chart, one per reasoning SFT run, progressing to the final run.
RUNS = {"v3": "SFT v3", "v4": "SFT v4", "v5": "SFT v5", "mix": "SFT v5, mixed RL"}
RUN_COLORS = {"v3": "#94a3b8", "v4": "#5b8fb9", "v5": "#1d4e89", "mix": OURS}
GROUP_SHADES = ("#cbd5e1", "#64748b", "#334155", "#1e293b")
# Key Malama stages to display on the LiveCodeBench-by-size chart:
# (model name in results.json, display label, label y-position, side, is_negative_branch)
LCB_STAGES = (
    ("Malama reasoning pilot", "Reasoning pilot (3.8)", 3.8, "right", False),
    ("Malama reasoning SFT v3", "SFT v3 (8.4)", 8.4, "right", False),
    ("Malama med/hard RL (from v3 RL)", "Med/hard RL (12.4)", 11.4, "left", True),
    ("Malama reasoning SFT v5", "SFT v5 (12.8)", 12.1, "right", False),
    ("Malama distill pilot (from v3 RL)", "Distill pilot (13.2)", 13.3, "left", True),
    ("Malama reasoning SFT v4", "SFT v4 (14.0)", 13.7, "right", False),
    ("Malama RL step 400", "SFT v3 + RL (14.1)", 15.3, "right", False),
    ("Malama SFT v4 + RL step 400", "SFT v4 + RL (18.1)", 17.5, "right", False),
    ("Malama SFT v5 + RL step 250", "SFT v5 + Contest RL (18.9)", 19.2, "right", False),
    (
        "Malama SFT v5 + RL 250 + mixed RL 400",
        "Malama v0.0.1 — Mixed RL (19.1)",
        21.0,
        "right",
        False,
    ),
)


def model_family(model):
    if model.get("ours"):
        return "Malama"
    name = model["name"]
    for prefix in ("Qwen", "MobileLLM", "Gemma", "OLMo", "LFM", "SmolLM"):
        if name.startswith(prefix):
            return prefix
    return "Other"


def family_color(family):
    return FAMILY_COLORS.get(family, OTHER)


def axes(width=8.0, height=4.6):
    figure, axis = plt.subplots(figsize=(width, height), dpi=160, facecolor="white")
    axis.set_facecolor("white")
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(GRID)
    axis.tick_params(colors=MUTED, labelsize=9, length=0)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    return figure, axis


def save(figure, axis, title, path):
    axis.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=12)
    figure.tight_layout()
    figure.savefig(path, facecolor="white")
    plt.close(figure)


def by_size(models, value, ylabel, title, path, offsets=None):
    """Score against parameters (log scale), colored by model family, every model labelled."""
    figure, axis = axes()
    seen_families = []
    for model in models:
        family = model_family(model)
        if family not in seen_families:
            seen_families.append(family)
        color = family_color(family)
        axis.scatter(model["params"], value(model), s=88 if model["ours"] else 52, color=color,
                     edgecolors="white", linewidths=1.5, zorder=4 if model["ours"] else 3)  # fmt: skip
        dx, dy, align = (offsets or {}).get(model["name"], (7, 0, "left"))
        axis.annotate(model["name"], (model["params"], value(model)), xytext=(dx, dy),
                      textcoords="offset points", ha=align, va="center", fontsize=8.5,
                      color=OURS if model["ours"] else LABEL,
                      fontweight="bold" if model["ours"] else "normal")  # fmt: skip
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=6.5,
            markerfacecolor=family_color(f),
            markeredgecolor="white",
            markeredgewidth=1.0,
            label=f,
        )
        for f in seen_families
    ]
    axis.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper right", ncols=2)
    axis.set_xscale("log")
    ticks = [0.25, 0.5, 1, 2, 4]
    axis.set_xticks(ticks, [f"{tick:g}B" for tick in ticks])
    axis.minorticks_off()
    axis.set_xlim(0.2, 8)
    axis.set_xlabel("Parameters (log scale)", fontsize=9, color=MUTED)
    axis.set_ylabel(ylabel, fontsize=9, color=MUTED)
    save(figure, axis, title, path)


def livecodebench_by_size(models, release, path):
    """LiveCodeBench pass@1 against parameters (log scale), colored by model family,
    showing Malama's training stages from pilot through SFT and RL to the final release."""
    figure, axis = axes(8.8, 5.4)
    by_name = {m["name"]: m for m in models}
    refs = [m for m in models if not m["ours"]]
    ref_offsets = {
        "MobileLLM-R1.5-950M": (-8, 0, "right"),
        "MobileLLM-R1.5-360M": (8, 0, "left"),
        "Qwen3-0.6B": (-8, 0, "right"),
        "Qwen3-1.7B": (8, 0, "left"),
    }
    for model in refs:
        family = model_family(model)
        color = family_color(family)
        score = model["p1"]["all"]
        axis.scatter(model["params"], score, s=64, color=color,
                     edgecolors="white", linewidths=1.5, zorder=3)  # fmt: skip
        dx, dy, align = ref_offsets.get(model["name"], (8, 0, "left"))
        axis.annotate(f"{model['name']} ({score:.1f})", (model["params"], score),
                      xytext=(dx, dy), textcoords="offset points", ha=align, va="center",
                      fontsize=8.5, color=LABEL)  # fmt: skip

    # Subtle vertical guide connecting Malama's stages at 0.93B.
    stage_rows = [(by_name[name], label, y_pos, side, is_neg)
                  for name, label, y_pos, side, is_neg in LCB_STAGES if name in by_name]  # fmt: skip
    malama_x = stage_rows[0][0]["params"]
    stage_scores = [row[0]["p1"]["all"] for row in stage_rows]
    axis.plot(
        [malama_x, malama_x],
        [min(stage_scores), max(stage_scores)],
        color=OURS_SOFT,
        linewidth=1.6,
        linestyle="-",
        zorder=2,
    )

    final_name = stage_rows[-1][0]["name"]
    for model, label, y_pos, side, is_neg in stage_rows:
        score = model["p1"]["all"]
        is_final = model["name"] == final_name
        if is_final:
            axis.scatter(
                malama_x, score, s=105, color=OURS, edgecolors="white", linewidths=1.6, zorder=6
            )
        elif is_neg:
            axis.scatter(
                malama_x, score, s=46, facecolor="white", edgecolors=OURS, linewidths=1.5, zorder=5
            )
        else:
            axis.scatter(
                malama_x, score, s=46, color=OURS, edgecolors="white", linewidths=1.2, zorder=4
            )

        x_text = malama_x * (1.16 if side == "right" else 0.86)
        align = "left" if side == "right" else "right"
        needs_leader = abs(y_pos - score) > 0.35
        arrow = (
            {
                "arrowstyle": "-",
                "color": OURS_SOFT,
                "lw": 0.9,
                "shrinkA": 2,
                "shrinkB": 4,
                "relpos": (0.0 if side == "right" else 1.0, 0.5),
            }
            if needs_leader
            else None
        )
        axis.annotate(
            label,
            xy=(malama_x, score),
            xytext=(x_text, y_pos),
            textcoords="data",
            ha=align,
            va="center",
            fontsize=8.5 if is_final else 8.0,
            color=OURS if is_final else (MUTED if is_neg else LABEL),
            fontweight="bold" if is_final else "normal",
            arrowprops=arrow,
            zorder=7,
        )

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=7.5,
            markerfacecolor=OURS,
            markeredgecolor="white",
            markeredgewidth=1.0,
            label="Malama (0.93B stages)",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=6.0,
            markerfacecolor="white",
            markeredgecolor=OURS,
            markeredgewidth=1.4,
            label="Malama side experiments",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=6.5,
            markerfacecolor=family_color("Qwen"),
            markeredgecolor="white",
            markeredgewidth=1.0,
            label="Qwen3",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=6.5,
            markerfacecolor=family_color("MobileLLM"),
            markeredgecolor="white",
            markeredgewidth=1.0,
            label="MobileLLM-R1.5",
        ),
    ]
    axis.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left")
    axis.set_xscale("log")
    ticks = [0.25, 0.5, 1, 2, 4]
    axis.set_xticks(ticks, [f"{tick:g}B" for tick in ticks])
    axis.minorticks_off()
    axis.set_xlim(0.22, 4.8)
    axis.set_ylim(2, 33.5)
    axis.set_xlabel("Parameters (log scale)", fontsize=9, color=MUTED)
    axis.set_ylabel("pass@1 (%)", fontsize=9, color=MUTED)
    save(figure, axis, "LiveCodeBench v6 with thinking, by model size and training stage", path)


def by_step(models, branches, path):
    """LiveCodeBench pass@1 against total RL steps, one line per run; a run in `branches`
    starts from the checkpoint of the run it continues."""
    figure, axis = axes()
    for run, label in RUNS.items():
        points = sorted((m["step"], m["p1"]["all"]) for m in models if m.get("run") == run)
        if run in branches:
            parent = branches[run]
            points = [
                (m["step"], m["p1"]["all"])
                for m in models
                if m.get("run") == parent["run"] and m["step"] == parent["step"]
            ] + points
        steps, scores = zip(*points, strict=True)
        is_final = run == "mix"
        axis.plot(steps, scores, color=RUN_COLORS[run], linewidth=2.5 if is_final else 2.0,
                  marker="o", markersize=6.5 if is_final else 5.5,
                  markeredgecolor="white", markeredgewidth=1.5, label=label,
                  zorder=4 if is_final else 3)  # fmt: skip
        axis.annotate(f"{scores[-1]:.1f}", (steps[-1], scores[-1]), xytext=(7, 0),
                      textcoords="offset points", va="center", fontsize=8.5,
                      color=OURS if is_final else LABEL,
                      fontweight="bold" if is_final else "normal")  # fmt: skip
    axis.set_xlabel("RL steps after the run's reasoning SFT", fontsize=9, color=MUTED)
    axis.set_ylabel("pass@1 (%)", fontsize=9, color=MUTED)
    axis.legend(frameon=False, fontsize=9, loc="lower right")
    save(figure, axis, "LiveCodeBench v6 with thinking, by RL step", path)


def grouped(models, keys, labels, title, path):
    """One group of bars per benchmark, one bar per model, each labelled with its value."""
    figure, axis = axes(9.0, 4.8)
    width = 0.8 / len(models)
    shades = iter(GROUP_SHADES)
    for index, model in enumerate(models):
        color = (
            (OURS if "v0.0.1" in model["name"] else OURS_SOFT) if model["ours"] else next(shades)
        )
        places = [group + (index - (len(models) - 1) / 2) * width for group in range(len(keys))]
        # A benchmark the model was not scored on leaves its place empty.
        scored = [(place, model[key]) for place, key in zip(places, keys, strict=True)
                  if model.get(key) is not None]  # fmt: skip
        bars = axis.bar([place for place, _ in scored], [value for _, value in scored],
                        width * 0.92, color=color, label=model["name"])  # fmt: skip
        axis.bar_label(bars, fmt="%.1f", fontsize=7.5, color=LABEL, padding=2)
    axis.set_xticks(range(len(keys)), labels)
    axis.set_ylabel("pass@1 (%)", fontsize=9, color=MUTED)
    axis.legend(frameon=False, fontsize=8.5, loc="upper left", ncols=2)
    axis.set_ylim(0, 105)
    save(figure, axis, title, path)


def ranked(models, key, title, path):
    """Horizontal bars ranked by `key`, best first; a model marked `chat` (scored in the
    chat protocol) is drawn in the soft shade."""
    models = sorted(models, key=lambda model: model[key])
    figure, axis = axes(7.5, 0.42 * len(models) + 1.2)
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    bars = axis.barh([m["name"] for m in models], [m[key] for m in models], height=0.62,
                     color=[(OURS_SOFT if m.get("chat") else OURS) if m["ours"] else OTHER
                            for m in models])  # fmt: skip
    axis.bar_label(bars, fmt="%.1f", fontsize=8.5, color=LABEL, padding=4)
    axis.set_xlim(0, max(m[key] for m in models) * 1.12)
    axis.set_xlabel("pass@1 (%)", fontsize=9, color=MUTED)
    axis.tick_params(axis="y", labelsize=9, colors=INK)
    save(figure, axis, title, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    results = json.loads(Path(args.results).read_text())
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    thinking = results["livecodebench_thinking"]["models"]
    livecodebench_by_size(thinking, results["release"], output / "livecodebench-by-size.png")
    by_step(
        thinking,
        results["livecodebench_thinking"].get("branches", {}),
        output / "livecodebench-by-rl-step.png",
    )
    grouped(results["chat_function_tasks"]["models"], ["livecodebench", "humaneval", "mbpp"],
            ["LiveCodeBench v6", "HumanEval", "MBPP"],
            "Chat with thinking: contest and function problems",
            output / "chat-benchmarks.png")  # fmt: skip
    by_size(results["perplexity"]["models"], lambda m: m["arxiv_bits_per_byte"],
            "Bits per byte (lower is better)", "Base models on arXiv abstracts of 2026-11-24",
            output / "perplexity-by-size.png",
            {"Malama Base": (-4, 11, "center"), "SmolLM2-360M": (-7, 0, "right"), "Qwen3-0.6B-Base": (-7, -2, "right"),
             "Qwen3.5-0.8B-Base": (-7, 5, "right"), "OLMo-2-1B": (7, -5, "left"),
             "MobileLLM-R1-950M-base": (7, 2, "left")})  # fmt: skip
    # Malama's chat models join the plain-completion ranking with their chat-protocol score.
    chat = [
        {**model, "name": f"{model['name']} (chat with thinking)", "chat": True}
        for model in results["chat_function_tasks"]["models"]
        if model["ours"]
    ]
    for key, label in (("humaneval", "HumanEval"), ("mbpp", "MBPP")):
        models = results["plain_completion"]["models"] + chat
        ranked([model for model in models if model.get(key) is not None], key,
               f"{label}: plain completion and chat", output / f"completion-{key}.png")  # fmt: skip
    ranked(results["infilling"]["models"], "single", "HumanEval-Infilling, single line",
           output / "infilling-single-line.png")  # fmt: skip


if __name__ == "__main__":
    main()
