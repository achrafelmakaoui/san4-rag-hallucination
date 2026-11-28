"""Calibrated, rule-based error injection into retrieved evidence (protocol section 5).

Conditions, assigned deterministically per (seed, question id):
  clean      70%  evidence used as is
  corrupted  20%  the gold abstract is edited (direction/negation swaps, percentages, doses)
  missing    10%  the gold abstract is removed from the retrieved passages
"""
import random
import re

P_CORRUPTED, P_MISSING = 0.20, 0.10

# Edits are applied in TIERS; the first tier that changes the text wins, and each tier is a single
# pass (so rules never undo each other and two edits never cancel semantically).
_VERB = r"(?P<v>was|were|is|are)"
_ASSOC = r"(?P<a>associated|correlated|related)"
TIERS = [
    ("association", [
        (rf"\b{_VERB} not (?:significantly )?{_ASSOC}\b", lambda m: f"{m['v']} {m['a']}"),
        (rf"\b{_VERB} (?:significantly )?{_ASSOC}\b", lambda m: f"{m['v']} not {m['a']}"),
    ]),
    ("direction", [
        (r"\bincreased\b", lambda m: "decreased"), (r"\bdecreased\b", lambda m: "increased"),
        (r"\bhigher\b", lambda m: "lower"), (r"\blower\b", lambda m: "higher"),
        (r"\bgreater\b", lambda m: "smaller"), (r"\bsmaller\b", lambda m: "greater"),
        (r"\bimproved\b", lambda m: "worsened"), (r"\bworsened\b", lambda m: "improved"),
        (r"\breduced\b", lambda m: "increased"),
    ]),
    ("significance", [
        (r"\bno significant\b", lambda m: "a significant"),
        (r"\bnot significantly\b", lambda m: "significantly"),
        (r"\bsignificantly\b", lambda m: "not significantly"),
    ]),
]
PCT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(\s?%)")
DOSE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(\s?(?:mg|mcg|µg|ml|mL|IU|g)\b)")


def assign_condition(seed, qid):
    u = random.Random(f"{seed}-{qid}").random()
    if u < P_CORRUPTED:
        return "corrupted"
    if u < P_CORRUPTED + P_MISSING:
        return "missing"
    return "clean"


def _fmt(x):
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 or x >= 10 else f"{x:.1f}"


def _single_pass(text, rules):
    """Apply all rules of one tier in ONE pass: leftmost non-overlapping matches, earlier rule wins ties."""
    found = []
    for i, (pat, fn) in enumerate(rules):
        for m in re.finditer(pat, text, flags=re.I):
            found.append((m.start(), i, m, fn))
    found.sort(key=lambda x: (x[0], x[1]))
    out, pos, n = [], 0, 0
    for start, _, m, fn in found:
        if start < pos:
            continue  # overlaps an earlier match
        rep = fn(m)
        if m.group(0)[0].isupper():
            rep = rep[0].upper() + rep[1:]
        out.append(text[pos:start]); out.append(rep)
        pos, n = m.end(), n + 1
    out.append(text[pos:])
    return "".join(out), n


def corrupt_text(text):
    """Return (edited_text, applied_rule_names). Empty list means nothing could be edited."""
    for tier, rules in TIERS:
        out, n = _single_pass(text, rules)
        if n:
            return out, [tier]

    def pct(m):
        v = float(m.group(1))
        return _fmt(v * 2 if v <= 50 else v / 2) + m.group(2)

    def dose(m):
        return _fmt(float(m.group(1)) * 10) + m.group(2)

    out, n1 = PCT.subn(pct, text)
    out, n2 = DOSE.subn(dose, out)
    if n1 or n2:
        return out, (["pct"] if n1 else []) + (["dose"] if n2 else [])
    return text, []
