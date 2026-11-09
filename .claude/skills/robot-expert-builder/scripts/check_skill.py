"""Structural test of this skill: frontmatter, every referenced file exists, scripts executable and syntactically valid.
  python3 scripts/check_skill.py        (run from the skill folder or anywhere)
Core files (SKILL.md, references/) must be self-contained; only examples/*.md may cite the host project's own scripts.
Behaviour tests live in evals/evals.json (plan-only prompts with assertions)."""
import json, os, re, subprocess, sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
repo = os.path.abspath(f"{root}/../../..")  # host project, only meaningful when installed under <project>/.claude/skills/
errs = []
s = open(f"{root}/SKILL.md").read()
m = re.match(r"---\nname: (.+)\ndescription: (.+)\n---\n", s)
if not m:
    errs.append("SKILL.md frontmatter (name, description) missing or malformed")
else:
    if m[1] != os.path.basename(root):
        errs.append(f"name {m[1]!r} != directory {os.path.basename(root)!r}")
    if len(m[2]) > 1024:
        errs.append(f"description too long: {len(m[2])}")
core = [f"{root}/SKILL.md"] + [f"{root}/references/{x}" for x in os.listdir(f"{root}/references")]
examples = [os.path.join(d, x) for d, _, fs in os.walk(f"{root}/examples") for x in fs if x.endswith(".md")]
for f in core + examples:
    for ref in set(re.findall(r"`((?:references|scripts|assets|examples)/[\w./-]+)`", open(f).read())):
        ok = os.path.exists(f"{root}/{ref}") or f in examples  # examples cite the original project's own scripts, which are not part of the skill
        if not ok:
            errs.append(f"{os.path.relpath(f, root)} references missing {ref}")
for x in os.listdir(f"{root}/scripts"):
    p = f"{root}/scripts/{x}"
    if x.endswith(".sh"):
        if not os.access(p, os.X_OK):
            errs.append(f"{x} not executable")
        if subprocess.run(["bash", "-n", p]).returncode:
            errs.append(f"{x} bash syntax error")
for t in ("assets/pipeline.sh.template", "examples/bolt-unscrewing/pipeline.sh.template"):
    if subprocess.run(["bash", "-n", f"{root}/{t}"]).returncode:
        errs.append(f"{t} syntax error")
ev = json.load(open(f"{root}/evals/evals.json"))
if not all(e["prompt"] and e["assertions"] for e in ev["evals"]):
    errs.append("evals.json: empty prompt/assertions")
print("FAIL:\n  " + "\n  ".join(errs) if errs else f"PASS: structure ok, {len(ev['evals'])} behaviour evals defined")
sys.exit(1 if errs else 0)
