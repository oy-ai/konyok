#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei Iashchak and oy-ai contributors
"""Secrets scan that proves what it read (tool.sh gitleaks; judged by report.py as health-secrets): the added lines of a commit
range, and every file of the range's last commit in full. The second part finds what a diff hides, such as a new key body
under the unchanged first line of a key file.

gitleaks ends with exit code 0 although it stopped early: a single warning of git on stderr is enough, and then a range is
"0 commits scanned, no leaks" or a whole history lacks its last findings with the full commit count. So its exit code is not
used. Git is asked for the same range: the number of commits that add or change text, and the bytes of their added lines; and
for the bytes of all files. The scan counts only when gitleaks reports exactly these numbers and no error, and the history is
not a shallow one. Files that gitleaks passes over because of their name (*.bin, images, lock files) are read under another one.

Known harmless findings: tools/health/leaks-known.txt (value, rule and file), and .gitleaksignore for single old commits.

Usage: leaks.py OUT [RANGE]     RANGE as for git log, default HEAD (the whole history of the checkout); run in the repository
Writes OUT/gitleaks.json (rule, file, line; never the value) and OUT/gitleaks-scan.json {"incomplete": null | why, ...}. Exit 0
in both cases: report.py turns an incomplete scan into "no data", which blocks."""
import collections, hashlib, json, os, re, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def expected(rng):
    """(commits, bytes of added lines) of the range, counted from git's own diff."""
    log = subprocess.Popen(["git", "log", "-p", "-U0", "--full-history", rng], stdout=subprocess.PIPE)
    commits = size = left = 0
    fresh = gone = added = False
    for line in log.stdout:
        if left:
            if line[:1] == b"+":
                size += len(line) - 1
                left -= 1
                added = True
        elif line.startswith(b"commit "):
            fresh = True
        elif line.startswith(b"diff --git "):
            gone = added = False
        elif line.startswith(b"deleted file mode"):
            gone = True
        elif line.startswith(b"\\ No newline"):
            size -= added
            added = False
        elif line.startswith(b"@@ "):
            added = False
            if not gone:
                commits += fresh
                fresh = False
                span = line.split(b" ")[2]
                left = int(span.split(b",")[1]) if b"," in span else 1
        else:
            added = False
    if log.wait():
        raise RuntimeError(f"git log ended with {log.returncode}")
    return commits, size


def gitleaks(mode, where, *more):
    """(findings, bytes read, log, why it stopped early) of one run. The findings come through a pipe and stay in memory."""
    run = subprocess.run(["gitleaks", mode, where, "--no-banner", "--ignore-gitleaks-allow", "--log-level", "debug", "--exit-code", "0",
                          "--report-format", "json", "--report-path", "-", *more], capture_output=True, text=True, errors="replace")
    log = re.sub(r"\x1b\[[0-9;]*m", "", run.stderr)
    print("\n".join(l for l in log.splitlines() if " DBG " not in l), file=sys.stderr)
    size = re.search(r"scanned ~?(\d+) bytes", log)
    why = next((l for l in log.splitlines() if re.search(r"\b(ERR|FTL)\b", l)), run.returncode or None)
    try: found = json.loads(run.stdout)
    except ValueError: found, why = [], why or "no list of findings"
    return found, int(size[1]) if size else 0, log, why and f"gitleaks stopped early: {why}"[:160]


def files(rev):
    """(findings, bytes read, bytes in git, names read a second time, why it stopped early) for all files of a commit."""
    tree = subprocess.run(["git", "ls-tree", "-r", "-l", "-z", rev], capture_output=True, check=True).stdout.split(b"\0")
    want = sum(int(entry.split()[3]) for entry in tree if entry.startswith(b"100"))
    with tempfile.TemporaryDirectory() as work:
        work = os.path.realpath(work)
        os.mkdir(f"{work}/tree"); os.mkdir(f"{work}/again")
        subprocess.run(["git", "archive", "-o", f"{work}/tree.tar", rev], check=True)
        subprocess.run(["tar", "-xf", f"{work}/tree.tar", "-C", f"{work}/tree"], check=True)
        found, got, log, why = gitleaks("dir", f"{work}/tree")
        for finding in found: finding["File"] = os.path.relpath(finding["File"], f"{work}/tree")
        passed = [m.strip('"') for m in re.findall(r"skipping file: .*?path=(.*)", log)]
        names = [os.path.relpath(name, f"{work}/tree") for name in passed if os.path.isfile(name)]
        for i, name in enumerate(names): shutil.copyfile(f"{work}/tree/{name}", f"{work}/again/{i}.txt")
        if names and not why:
            second, more, _, why = gitleaks("dir", f"{work}/again")
            for finding in second: finding["File"] = names[int(os.path.basename(finding["File"])[:-4])]
            found, got = found + second, got + more
    return found, got, want, names, why


def scan(rng):
    """(findings, what gitleaks says it read or why the scan does not count)."""
    if subprocess.run(["git", "rev-parse", "--is-shallow-repository"], capture_output=True, text=True).stdout.strip() != "false":
        return [], {"incomplete": "the checkout does not hold the whole history"}
    try:
        want = expected(rng)
        found, size, log, why = gitleaks("git", ".", "--log-opts", f"--full-history {rng}")
        if why: return found, {"incomplete": why}
        commits = re.search(r"(\d+) commits scanned", log)
        got = (int(commits[1]) if commits else 0, size)
        if got != want: return found, {"incomplete": f"gitleaks read {got[0]} commits, {got[1]} bytes; the range has {want[0]}, {want[1]}"}
        inside, read, whole, again, why = files(rng.split("..")[-1] or "HEAD")
    except (RuntimeError, subprocess.CalledProcessError) as e:
        return [], {"incomplete": str(e)[:160]}
    if not why and read != whole: why = f"gitleaks read {read} bytes of the files; they hold {whole}"
    kinds = collections.Counter(os.path.splitext(name)[1] or name for name in again)
    return found + inside, {"incomplete": why, "range": rng, "commits": got[0], "bytes": got[1], "file_bytes": read,
                            "read_again": len(again), "read_again_kinds": dict(kinds)}


def unknown(found):
    """The findings that are not on the list of known ones, each value once per file, without the value."""
    with open(f"{HERE}/leaks-known.txt") as f:
        seen = {tuple(line.split(None, 2)) for line in f.read().splitlines() if line and not line.startswith("#")}
    left = []
    for finding in found:
        key = (hashlib.sha256(finding["Secret"].encode()).hexdigest(), finding["RuleID"], finding["File"])
        if key in seen: continue
        seen.add(key)
        left.append({"RuleID": key[1], "File": key[2], "StartLine": finding["StartLine"], "Fingerprint": finding["Fingerprint"] if finding["Commit"] else f"{key[2]}:{key[1]}:{finding['StartLine']}"})
    return left


def main():
    out, rng = os.path.abspath(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "HEAD"
    n = int(os.environ.get("GIT_CONFIG_COUNT") or 0)
    os.environ.update({"GIT_CONFIG_COUNT": str(n + 1), f"GIT_CONFIG_KEY_{n}": "core.commitGraph", f"GIT_CONFIG_VALUE_{n}": "false"})
    for name in ("gitleaks.json", "gitleaks-scan.json"):
        if os.path.exists(f"{out}/{name}"): os.remove(f"{out}/{name}")
    found, result = scan(rng)
    with open(f"{out}/gitleaks.json", "w") as f: json.dump(unknown(found), f)
    with open(f"{out}/gitleaks-scan.json", "w") as f: json.dump(result, f)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
