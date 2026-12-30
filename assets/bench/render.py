#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes the benchmark charts and the generated parts of the README and docs/benchmarks.md from qwen4-m5-ultra.json.

    python3 assets/bench/render.py            write them
    python3 assets/bench/render.py --check    fail if they do not match the data file
"""
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
NAME = "konyok"
RIVAL = "llama.cpp"
PENDING = "PENDING"
MARKED = 20
HEADLINE = 64
PARTS = ("many_requests", "first_after_start", "long_prompts", "memory")
NO_CACHE = "`--cache-ram 0`"
WHY = "[Why, and how to avoid it](docs/benchmarks.md#accuracy)"
ACCURACY = "[Accuracy](#accuracy)"
FIRST_RUN = "[first run](#the-first-run)"
FRESH = "[fresh server](#the-first-run)"
OURS, OURS_PLAIN, THEIRS, THEIRS_MTP = "konyok", "konyok-no-mtp", "llama.cpp", "llama.cpp-mtp"
ORDER = [OURS, OURS_PLAIN, THEIRS_MTP, THEIRS]
LABEL = {
    OURS: f"{NAME}, MTP (default)",
    OURS_PLAIN: f"{NAME}, no MTP",
    THEIRS_MTP: f"{RIVAL}, MTP",
    THEIRS: f"{RIVAL}, no MTP (default)",
}
THEMES = {
    "light": {"ink": "#191919", "soft": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2", "page": "#ffffff",
              OURS: "#257de0", THEIRS: "#f47230"},
    "dark": {"ink": "#efefef", "soft": "#9c9c9c", "grid": "#303030", "axis": "#474747", "page": "#0d1117",
             OURS: "#338ced", THEIRS: "#e76624"},
}

data = json.loads((HERE / "qwen4-m5-ultra.json").read_text())
for part in ("long_prompts", "long_prompts_best"):
    data.setdefault(part, [])
many = {(c["series"], c["requests"]): c for c in data["many_requests"]}
long_prompts = {(c["series"], c["prompt_tokens"]): c for c in data["long_prompts"]}
memory = {(c["series"], c["requests"]): c for c in data["memory"]}
requests = sorted({c["requests"] for c in data["many_requests"]})
no_cache = data["llama_no_prompt_cache_64"]
uncached = bool(data["headline"] and data["headline"]["llama_prompt_cache_off"])
left_out = [n for n in requests if data["final"] and any(many[s, n]["status"] != "ok" for s in ORDER)]
if HEADLINE in left_out or requests[-1] != HEADLINE:
    sys.exit(f"render: the runs with {HEADLINE} requests are not clean, so there is no headline")
requests = [n for n in requests if n not in left_out]
for part in PARTS[1:]:
    if data["final"] and any(c["status"] != "ok" for c in data[part]):
        sys.exit(f"render: {part} has a cell that is not clean")
if data["final"] and (no_cache["status"] != "ok" or not data["headline"]):
    sys.exit("render: the run without prompt cache or the headline is missing")
lengths = sorted({c["prompt_tokens"] for c in data["long_prompts"]})
long_best = {c["prompt_tokens"]: c for c in data["long_prompts_best"]}
THEIRS_WIDE = long_best[lengths[0]] if lengths else None
if any(c["status"] != "ok" or c["settings"] != THEIRS_WIDE["settings"] for c in long_best.values()):
    sys.exit("render: long_prompts_best has a cell that is not clean, or its settings differ")


def value(cell, metric):
    if not data["final"] or cell["status"] != "ok" or cell.get("failed") or not cell.get(metric):
        return None
    number = cell[metric]
    return number["median"] if isinstance(number, dict) else number


def show(number, digits=0):
    return PENDING if number is None else f"{number:,.{digits}f}"


def marked(count):
    return f"{count}\N{SUPERSCRIPT ONE}" if count >= MARKED else str(count)


def best_rival(count, metric, pick=max):
    cells = [many[s, count] for s in (THEIRS, THEIRS_MTP)] + ([no_cache] if count == HEADLINE else [])
    numbers = [value(c, metric) for c in cells]
    return None if None in numbers else pick(numbers)


def joined(items):
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def chart(theme):
    colors = THEMES[theme]
    width, height, left, right, top, bottom = 480, 362, 48, 436, 108, 312
    points = {s: [value(many[s, n], "total_tok_s") for n in requests] for s in ORDER}
    known = [v for row in points.values() for v in row if v is not None]
    peak = max(known, default=1000)
    step = next(s for s in (50, 100, 200, 250, 500, 1000, 2000) if peak / s <= 5)
    limit = step * math.ceil(peak / step)
    x = [left + 22 + i * (right - left - 34) / (len(requests) - 1) for i in range(len(requests))]

    def y(v):
        return bottom - v / limit * (bottom - top)

    def text(px, py, body, size=13, fill="soft", anchor="start", weight=400):
        return (f'<text x="{px:.1f}" y="{py:.1f}" font-size="{size}" font-weight="{weight}" '
                f'fill="{colors[fill]}" text-anchor="{anchor}">{body}</text>')

    def color(series):
        return colors[OURS if series in (OURS, OURS_PLAIN) else THEIRS]

    def dot(series, px, py):
        fill = color(series) if series in (OURS, THEIRS_MTP) else colors["page"]
        halo = f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6" fill="{colors["page"]}"/>'
        return halo + (f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{fill}" stroke="{color(series)}" '
                       'stroke-width="2"/>')

    def dash(series):
        return "" if series in (OURS, THEIRS_MTP) else ' stroke-dasharray="5 5"'

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="t" '
           'font-family="system-ui, -apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif">',
           f'<title id="t">{alt()}</title>',
           text(8, 20, "Answer tokens per second, all requests together", 16, "ink", weight=600),
           text(8, 39, f'{data["model"]["name"]}, M5 Ultra, prompt time included, {RIVAL} {version(THEIRS)}')]
    for i, series in enumerate(ORDER):
        px, py = 8 + 226 * (i // 2), 62 + 20 * (i % 2)
        out.append(f'<line x1="{px}" y1="{py}" x2="{px + 30}" y2="{py}" stroke="{color(series)}" '
                   f'stroke-width="2"{dash(series)}/>' + dot(series, px + 15, py))
        out.append(text(px + 38, py + 4.5, LABEL[series], 13, "ink"))
    for tick in range(0, limit + 1, step):
        shade = "axis" if tick == 0 else "grid"
        out.append(f'<line x1="{left}" y1="{y(tick):.1f}" x2="{right}" y2="{y(tick):.1f}" stroke="{colors[shade]}"/>')
        out.append(text(left - 6, y(tick) + 4.5, f"{tick:,}", anchor="end"))
    for px, count in zip(x, requests):
        out.append(text(px, bottom + 19, marked(count), anchor="middle"))
    out.append(text((x[0] + x[-1]) / 2, bottom + 42, "requests at the same time", anchor="middle"))
    for series in reversed(ORDER):
        run = [(px, y(v)) for px, v in zip(x, points[series]) if v is not None]
        if len(run) == len(requests):
            path = " ".join(f"{px:.1f},{py:.1f}" for px, py in run)
            out.append(f'<polyline points="{path}" fill="none" stroke="{color(series)}" stroke-width="2" '
                       f'stroke-linejoin="round" stroke-linecap="round"{dash(series)}/>')
        out += [dot(series, px, py) for px, py in run]
    ends = sorted([y(points[s][-1]), show(points[s][-1])] for s in ORDER if points[s][-1] is not None)
    for upper, lower in zip(ends, ends[1:]):
        short = 15 - (lower[0] - upper[0])
        if short > 0:
            upper[0] -= short / 2
            lower[0] += short / 2
    out += [text(x[-1] + 11, py + 4.5, body, 13, "ink", weight=600) for py, body in ends]
    if len(known) < len(ORDER) * len(requests):
        out.append(text((left + right) / 2, (top + bottom) / 2, PENDING, 30, "soft", "middle", 600))
    return "\n".join(out + ["</svg>"]) + "\n"


def alt():
    rows = [f"{LABEL[s]}: " + ", ".join(show(value(many[s, n], "total_tok_s")) for n in requests) for s in ORDER]
    return (f"Answer tokens per second with prompt time included, at {joined(requests)} requests at the same time. "
            + ". ".join(rows) + ".")


def lead():
    """Total speed of the default and of the best llama.cpp run at the most requests, as the data file names them."""
    found = data["headline"]
    ours, rival = found["konyok_total_tok_s"], found["llama_total_tok_s"]
    if (ours, rival) != (value(many[OURS, HEADLINE], "total_tok_s"), best_rival(HEADLINE, "total_tok_s")):
        sys.exit("render: the headline does not match the cells of the data file")
    if ours <= rival:
        sys.exit("render: the default is not faster; write the first sentence by hand")
    return ours, rival


def spoken(factor):
    """The factor in round words; it never says more than the numbers do, except for "almost"."""
    hundredths = math.floor(factor * 100 + 1e-9)
    if 190 <= hundredths < 200:
        return "almost 2x"
    if 200 <= hundredths < 210:
        return "2x"
    if 210 <= hundredths < 240:
        return "more than 2x"
    if 240 <= hundredths < 250:
        return "almost 2.5x"
    return f"{hundredths // 10 / 10:.1f}x"


def headline():
    ours = rival = made = theirs = alone = alone_made = factor = PENDING
    if complete():
        factor = spoken(lead()[0] / lead()[1])
        ours, rival = (show(v) for v in lead())
        made, theirs = show(value(many[OURS, HEADLINE], "decode_tok_s")), show(best_rival(HEADLINE, "decode_tok_s"))
        alone, alone_made = (show(value(many[OURS, 1], m)) for m in ("total_tok_s", "decode_tok_s"))
    factor = factor[0].upper() + factor[1:]
    return (f"**{factor} {RIVAL} {version(THEIRS)} at {HEADLINE} requests at once. {ours} tokens per second against {rival}, "
            f"on one Mac Studio.**\n\nGeneration only, prompt time left out: {made} against {theirs}. That is all {HEADLINE} "
            f"requests together. One request alone gets {alone}, or {alone_made} for generation only.")


def small_table():
    out = [f"| requests at once | {NAME} | {RIVAL} {version(THEIRS)} |", "|---|---:|---:|"]
    for count in requests:
        out.append(f"| {marked(count)} | {show(value(many[OURS, count], 'total_tok_s'))} | "
                   f"{show(best_rival(count, 'total_tok_s'))} |")
    return "\n".join(out)


def caption():
    flags = ""
    if uncached:
        if value(no_cache, "decode_tok_s") != best_rival(HEADLINE, "decode_tok_s"):
            sys.exit("render: the best total and the best decode speed come from different runs; name both by hand")
        flags = (f" With {HEADLINE} requests, its own drafts ({drafts_per_step()} per step) and its prompt cache off "
                 f"({NO_CACHE}), {RIVAL} reached {show(lead()[1])} in total and {show(value(no_cache, 'decode_tok_s'))} for "
                 "generation only. The chart does not show that run.")
    return (f"{data['model']['name']} ({data['model']['quantization']}) on an M5 Ultra, in tokens per second with prompt time "
            f"included. Both servers were started with enough slots, everything else is {NAME}'s default. "
            f"For {NAME} we count the run after a warm-up. For {RIVAL} we count its best run, with MTP on or off.{flags}"
            f"{missing()}")


def footnote():
    return (f"\N{SUPERSCRIPT ONE} From {MARKED} requests on we miss our own accuracy target in one of four checks. {WHY}. "
            "You only get there if you raise the default of at most 8 slots.")


def drafts_per_step():
    settings_text = next(s["settings"] for s in data["series"] if s["id"] == THEIRS_MTP)
    found = re.search(r"--spec-draft-n-max (\d+)", settings_text)
    if not found:
        sys.exit("render: the settings of llama.cpp with MTP do not name --spec-draft-n-max")
    return found[1] if complete() else PENDING


def complete():
    return data["final"]


def missing():
    return f" The runs with {joined(left_out)} requests were disturbed, so we left them out." if left_out else ""


def found_build(engine):
    name = NAME if engine == OURS else RIVAL
    cells = [c for part in PARTS for c in data[part]] + [no_cache]
    builds = {c.get("build") for c in cells if c["series"].startswith(engine)}
    found = [re.search(r"(\d+\.\d+\.\d+)\S*.*commit ([0-9a-f]{7,})", b or "") for b in builds]
    if not all(found) or len({f[1] for f in found}) != 1 or (engine != OURS and len(found) != 1):
        sys.exit(f"render: {name} was measured with {len(builds)} builds, or a build has no version: {builds}")
    return found[0]


def our_builds():
    """What the runs with many requests say about the measured program. The headline has to come from the code of the release, except for how it reads long prompts."""
    commit = {n: re.search(r"commit ([0-9a-f]{7,})", many[OURS, n]["build"])[1] for n in requests}
    release = commit[HEADLINE]
    others = sorted({c for c in commit.values()} - {release})
    if not others:
        text = f"The measured program prints commit {release} with `--version`. "
    elif len(others) == 1:
        new, old = ([n for n in requests if commit[n] == c] for c in (release, others[0]))
        text = (f"Our default with {joined(new)} requests ran on the build that prints commit {release} with `--version`. With "
                f"{joined(old)} requests it ran on an earlier build of the same day, commit {others[0]}. ")
    else:
        sys.exit("render: the default was measured with more than two builds; write that sentence by hand")
    plain = {re.search(r"commit ([0-9a-f]{7,})", many[OURS_PLAIN, n]["build"])[1] for n in requests} - {release}
    if plain:
        text += (f"Our runs without MTP are from {'that build' if plain == set(others) else 'build ' + joined(sorted(plain))}, earlier the "
                 "same day and before our last change to attention. ")
    return (text + "Such a commit is from our internal repository, and you will not find it in the public one. The program "
            f"in the release differs from build {release} in how it reads long prompts, and Qwen4 takes about 1.6 seconds longer to "
            "load. The prompts here are too short for the first change. We ran the release twice as a check. It reached 1,050 tokens "
            "per second in total and 1,566 for decode only with 64 requests, and 170 and 177 with one.")


def version(engine):
    return found_build(engine)[1] if complete() else PENDING


def build(engine):
    if engine == OURS:
        return f"{NAME} {version(engine)}"
    return f"{RIVAL} {version(engine)} (commit {found_build(engine)[2] if complete() else PENDING})"


def heading(series):
    name, mode = LABEL[series].split(", ")
    return f"{name}<br>{mode}" if series in (OURS, OURS_PLAIN) else f"{name} {version(THEIRS)}<br>{mode}"


def many_table(metrics, digits=0, pick=max):
    out = ["<table>", '<tr><th rowspan="2">requests<br>at once</th>']
    out += [f'<th colspan="{len(metrics)}">{heading(s)}</th>' for s in ORDER]
    out += ["</tr>", "<tr>" + "".join(f"<th>{name}</th>" for name, _ in metrics) * len(ORDER) + "</tr>"]
    for count in requests:
        row = f"<tr><td>{marked(count)}</td>"
        for series in ORDER:
            for _, metric in metrics:
                numbers = [value(many[s, count], metric) for s in ORDER]
                shown = show(value(many[series, count], metric), digits)
                top = None not in numbers and shown == show(pick(numbers), digits)
                row += f'<td align="right">{f"<b>{shown}</b>" if top else shown}</td>'
        out.append(row + "</tr>")
    return "\n".join(out + ["</table>"])


def growing_tables():
    growing = data["growing_chat"]
    head = [f"{what}, {name}" for what in ("reading", "writing") for name in growing["programs"]]
    out, last = [], None
    for row in growing["rows"]:
        name = f"{row['model']}, matrix units{'' if row['matrix_units'] else ' off'}"
        if name != last:
            out += [*([""] if out else []), f"**{name}**", "", "| tokens in the chat | " + " | ".join(head) + " |", "|---:|" + "---:|" * len(head)]
            last = name
        cells = [f"**{n:,}**" if n == max(speeds) else f"{n:,}" for speeds in (row["read"], row["write"]) for n in speeds]
        out.append(f"| {row['tokens']:,} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def long_table():
    if not lengths:
        return growing_tables()
    wide = THEIRS_WIDE["tokens_per_step"]
    names = (NAME, f"{RIVAL} {version(THEIRS)}, default", f"{RIVAL} {version(THEIRS)}, {wide:,} per step")
    out = ["| one long prompt | " + " | ".join(f"{name}, {unit}" for unit in ("prompt tokens/s", "first token") for name in names)
           + " |", "|---|" + "---:|" * 6]
    for length in lengths:
        cells = [f"{length:,} tokens"]
        for metric, digits, unit, pick in (("prompt_tok_s", 0, "", max), ("first_token_s", 2, " s", min)):
            row = [value(c, metric) for c in (long_prompts[OURS, length], long_prompts[THEIRS, length], long_best[length])]
            for number in row:
                shown = show(number, digits) + unit
                top = None not in row and show(number, digits) == show(pick(row), digits)
                cells.append(f"**{shown}**" if top else shown)
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n\n" + long_notes(wide)


def long_notes(wide):
    default = min(int(step) for step in long_best[lengths[0]]["all_steps"])
    flags = THEIRS_WIDE["settings"].removeprefix("engine defaults plus ")
    rounds = min(c["rounds"] for c in long_best.values())
    starts = "one server start" if rounds == 1 else f"the median of {rounds} server starts"
    ratio = [value(long_prompts[OURS, n], "prompt_tok_s") / value(long_best[n], "prompt_tok_s") for n in lengths]
    if min(ratio) <= 1:
        sys.exit("render: llama.cpp reads a long prompt faster; write that sentence by hand")
    factors = [f"{math.floor(100 * r) / 100:.2f}" for r in ratio[:-1]]
    return (f"By default {NAME} reads {wide:,} tokens per step and {RIVAL} {default}. With `{flags}` {RIVAL} reads {wide:,} too, "
            f"and of the sizes we tried that was its fastest at every length. That column is {starts} on a slightly busy Mac.\n\n"
            f"Against that setting we are {' and '.join(factors)} times as fast at {joined([f'{n:,}' for n in lengths[:-1]])} "
            f"tokens. At {lengths[-1]:,} the two are close, and our lead is only about {math.floor(100 * (ratio[-1] - 1))} %.")


def settings():
    dates = sorted({d[:10] for part in ("many_requests", "long_prompts") for c in data[part] for d in c.get("dates", [])})
    slots = {}
    for cell in data["many_requests"]:
        slots.setdefault(cell["slots"], set()).add(cell["requests"])
    slot_text = " and ".join(f"{s} slots for {min(n)}{f' to {max(n)}' if len(n) > 1 else ''} requests"
                             for s, n in sorted(slots.items()))
    when = PENDING
    if complete():
        when = " to ".join(sorted({dates[0], dates[-1]}))
    return (f"The model is {data['model']['name']} in {data['model']['quantization']}. We compared {build(OURS)} with "
            f"{build(THEIRS)} on {when}. {our_builds()}\n\n"
            f"Every request asks for {data['answer_tokens']} tokens. The servers had {slot_text}, "
            f"with {data['context_per_request']:,} tokens of context each. "
            f"{RIVAL} with MTP ran with `--spec-draft-n-max {drafts_per_step()}`. Everything else is the default of each "
            f"engine.{missing()}\n\n{files_and_starts()}")


def day(version):
    year, month, date = version.split("-")
    return f"{int(date)} {('January February March April May June July August September October November December').split()[int(month) - 1]} {year}"


def files_and_starts():
    """Which version of the model file every series was measured with, and how many server starts are behind a value."""
    old, new = data["model"]["versions"]
    if old["files"][1] != new["files"][1] or new["files"] != data["model"]["files"]:
        sys.exit("render: the versions of the model file differ in another way than the text says; write it by hand")
    out = [f"The model file comes in two parts. On {day(new['published'])} the publisher replaced the first one, and only the MTP "
           "head in it is different. So we measured everything that uses MTP in this section again. The runs without MTP are "
           f"with the file of {day(old['published'])}.", "",
           "| engine | model file | server starts at " + joined(requests) + " requests |", "|---|---|---|"]
    rows = [(heading(s).replace("<br>", ", "), [many[s, n] for n in requests]) for s in ORDER]
    for name, cells in rows + [(f"{RIVAL} {version(THEIRS)}, MTP, {NO_CACHE}", [no_cache])]:
        used = {c["model_file"] for c in cells}
        if len(used) != 1:
            sys.exit(f"render: {name} was measured with more than one model file")
        starts = joined([c["rounds"] for c in cells]) if len(cells) > 1 else f"{cells[0]['rounds']} at {HEADLINE}"
        out.append(f"| {name} | {day(used.pop())} | {starts} |")
    out += ["", f"Where there is more than one start, the number is the median. For {RIVAL} with MTP we left out one start at 1 and 8 "
            "requests, because another program was busy on the Mac.", "", "| part of the file | sha256 |", "|---|---|"]
    out += [f"| first, {day(v['published'])} | `{v['files'][0]['sha256']}` |" for v in (new, old)]
    out.append(f"| second, both versions | `{new['files'][1]['sha256']}` |")
    return "\n".join(out)


def best_run():
    if not complete():
        return f"{RIVAL}'s best total over all request counts was {PENDING}."
    ours, rival = lead()
    best, count = max((best_rival(n, "total_tok_s"), n) for n in requests)
    exact = [math.floor(100 * ours / s) / 100 for s in (rival, best)]
    if count == HEADLINE:
        return (f"At {HEADLINE} requests we are {exact[0]:.2f} times as fast in total. There {RIVAL} also has its best total "
                f"over all request counts, {show(best)}. Its best in decode only is "
                f"{show(best_rival(HEADLINE, 'decode_tok_s'))}, against our {show(value(many[OURS, HEADLINE], 'decode_tok_s'))}."
                + (f" Both came from the run with {NO_CACHE}, which is not in the table." if uncached else ""))
    return (f"At {HEADLINE} requests we are {exact[0]:.2f} times as fast in total. {RIVAL}'s best total over all "
            f"request counts was {show(best)} at {plural([count])}, and against that the factor is {exact[1]:.2f}.")


def runs_table():
    """Both runs of every server at the most requests, so that nothing the headline leaves out is hidden."""
    out = ["| engine | first run | second run |", "|---|---:|---:|"]
    rows = [(heading(s).replace("<br>", ", "), many[s, HEADLINE]) for s in ORDER]
    rows.append((f"{RIVAL} {version(THEIRS)}, MTP, {NO_CACHE}", no_cache))
    for name, cell in rows:
        pair = [show(cell[run]["total_tok_s"]["median"] if data["final"] else None) for run in ("first_wave", "after_warm_up")]
        out.append(f"| {name} | {pair[0]} | {pair[1]} |")
    return "\n".join(out)


def definitions():
    meaning = data["meaning"]
    return (f"Total: {meaning['total_tok_s']}. Decode only: {meaning['decode_tok_s']}.\n\n"
            f"Warm-up: {meaning['warm_up']}.")


def plural(counts):
    return f"{joined(counts)} request{'' if counts == [1] else 's'}"


def behind():
    lines = []
    if not complete():
        lines.append(f"- {PENDING}")
    else:
        for name, metric, pick in (("in total speed", "total_tok_s", max), ("in decode only", "decode_tok_s", max),
                                   ("to the first token", "first_token_s", min)):
            lost = [n for n in requests if pick(value(many[OURS, n], metric), best_rival(n, metric, pick)) !=
                    value(many[OURS, n], metric)]
            if lost:
                lines.append(f"- {RIVAL} is faster {name} at {plural(lost)}.")
        first = many[OURS, HEADLINE]["first_wave"]["total_tok_s"]["median"]
        if first <= lead()[1]:
            lines.append(f"- Our {FIRST_RUN} at {HEADLINE} requests is slower than {RIVAL}'s best.")
        lost = [f"{n:,}" for n in lengths
                if value(long_prompts[OURS, n], "prompt_tok_s") <= value(long_best[n], "prompt_tok_s")]
        if lost:
            lines.append(f"- {RIVAL} reads prompts of {joined(lost)} tokens faster.")
        cold = {c["series"]: value(c, "first_token_s") for c in data["first_after_start"]}
        if cold[THEIRS] <= cold[OURS]:
            lines.append(f"- On a {FRESH} {RIVAL} gives the first token sooner.")
        idle = [n for n in requests if value(many[OURS, n], "total_tok_s") <= value(many[OURS_PLAIN, n], "total_tok_s")]
        if idle:
            lines.append(f"- MTP does not make us faster at {plural(idle)}.")
    lines += ["- We use [more memory](#memory).", "- Small dense models are [slower](#other-models).",
              "- [Vulkan](#vulkan) is slower, and CUDA fails to load most of the models we tried."]
    return "\n".join(lines)


def cold_table():
    out = ["| engine | model file | total, tokens per second | first token |", "|---|---|---:|---:|"]
    for cell in data["first_after_start"]:
        name = NAME if cell["series"] == OURS else f"{RIVAL} {version(THEIRS)}"
        out.append(f"| {name} | {day(cell['model_file'])} | {show(value(cell, 'total_tok_s'))} | {show(value(cell, 'first_token_s'), 2)} s |")
    return "\n".join(out)


def memory_table():
    out = [f"| slots | {NAME}, peak | {RIVAL} {version(THEIRS)}, peak |", "|---|---:|---:|"]
    for count in (8, 32):
        pair = [show(value(memory[s, count], "peak_gb"), 1) for s in (OURS, THEIRS)]
        out.append(f"| {count} | {pair[0]} GB | {pair[1]} GB |")
    return "\n".join(out)


def picture():
    return ('<picture>\n  <source media="(prefers-color-scheme: dark)" srcset="assets/bench/many-requests-dark.svg">\n'
            f'  <img src="assets/bench/many-requests-light.svg" width="640" alt="{alt()}">\n</picture>')


pages = {
    "README.md": {"top": "\n\n".join([headline(), picture(), small_table(), caption(), footnote()])},
    "docs/benchmarks.md": {
        "settings": settings(),
        "many": "\n\n".join([many_table([("total", "total_tok_s"), ("decode only", "decode_tok_s")]), definitions(),
                             f"\N{SUPERSCRIPT ONE} See {ACCURACY}.", best_run()]),
        "first-token": many_table([("seconds", "first_token_s")], 2, min),
        "runs": runs_table(),
        "cold": cold_table(),
        "behind": behind(),
        "memory": memory_table(),
        "long": long_table(),
    },
}
files = {HERE / f"many-requests-{theme}.svg": chart(theme) for theme in THEMES}
for page, blocks in pages.items():
    body = (ROOT / page).read_text()
    for name, part in blocks.items():
        body, count = re.subn(rf"(<!-- bench:{name} -->\n).*?(<!-- /bench:{name} -->)",
                              lambda m, part=part: f"{m[1]}{part}\n{m[2]}", body, flags=re.S)
        if count != 1:
            sys.exit(f"render: {page} has {count} blocks named {name}")
    files[ROOT / page] = body
stale = [path.name for path, body in files.items() if not path.exists() or path.read_text() != body]
if "--check" in sys.argv[1:]:
    if stale:
        sys.exit("render: not in step with the data file: " + ", ".join(stale))
else:
    for path, body in files.items():
        path.write_text(body)
