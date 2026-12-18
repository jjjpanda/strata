import bisect
import itertools
import re
from collections import defaultdict, deque

from .text import CODE, LINK, QUOTE, QUOTED, URL, WIKI, Unit, inline_code, words
from .tree import Tree

HEAD_SKIP_RELS = {"compound", "flat", "fixed", "goeswith"}

SPEAKER_PRONS = {
    "i", "me", "my", "mine", "myself",
    "you", "your", "yours", "yourself", "yourselves",
    "we", "us", "our", "ours", "ourselves",
}

ALL_PRONS = SPEAKER_PRONS | {
    "it", "its", "itself",
    "they", "them", "their", "theirs", "themselves",
    "this", "that", "these", "those",
    "he", "him", "his", "himself",
    "she", "her", "hers", "herself",
    "one", "ones",
}

SHELL_NOUNS = {
    "thing", "way", "time", "part", "point", "case", "fact", "issue",
    "problem", "question", "reason", "result", "effect", "change", "step",
    "state", "status", "mode", "type", "kind", "form", "set", "list",
    "group", "item", "line", "file", "path", "folder", "dir", "user",
    "account", "run", "job", "check", "test", "call", "work", "use",
    "note", "detail", "info", "option", "value", "field", "name", "key",
    "id", "number", "count", "size", "order", "level", "place", "area",
    "side", "end", "start", "bit", "lot", "rest", "stuff", "one",
    "machine", "branch", "output", "input", "error", "fix", "edit",
}

MONTH_TOKENS = {
    "jan", "january", "feb", "february", "mar", "march", "apr", "april",
    "may", "jun", "june", "jul", "july", "aug", "august", "sep", "sept",
    "september", "oct", "october", "nov", "november", "dec", "december",
}

HYPHEN_PAT = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)+")
PLACEHOLDER = re.compile(r"(?<![a-zA-Z0-9])(code|link)(?![a-zA-Z0-9])")
URL_MARK, CODE_MARK = "\ue000", "\ue001"
MARKED = re.compile(rf"(?<![a-zA-Z0-9{URL_MARK}{CODE_MARK}])(code|link|{URL_MARK}|{CODE_MARK})(?![a-zA-Z0-9{URL_MARK}{CODE_MARK}])")
Placeholders = dict[tuple[int, bool | None, str], deque[str | None]]


def norm_hyphen(s: str) -> str:
    return re.sub(r"\s*-\s*", "-", s.lower().strip())


def mask(text: str) -> tuple[str, list[str]]:
    urls, codes = URL.findall(text), []

    def hide(match: re.Match) -> str:
        shown = CODE.sub(inline_code, match[0].replace(URL_MARK, "link"))
        if shown != "code":
            return match[0][1:-1]
        kept = iter(urls[match.string.count(URL_MARK, 0, match.start()):])
        codes.append(" ".join(re.sub(URL_MARK, lambda _: next(kept), match[0][1:-1]).split()))
        return CODE_MARK

    return CODE.sub(hide, URL.sub(URL_MARK, text)), codes


def line_placeholders(markdown: str) -> Placeholders:
    labels: Placeholders = defaultdict(deque)
    for num, raw in enumerate(markdown.splitlines(), 1):
        s, codes = mask(LINK.sub(r"\1", WIKI.sub(r"\1", QUOTE.sub("", raw))))
        q_spans = [(m.start(), m.end()) for m in QUOTED.finditer(s)]
        for m in MARKED.finditer(s):
            in_q = any(qs <= m.start() < qe for qs, qe in q_spans)
            kind, label = m[0], None
            if kind == URL_MARK:
                kind = label = "link"
            elif kind == CODE_MARK:
                kind, label = "code", f"`{codes[s.count(CODE_MARK, 0, m.start())]}`"
            labels[num, None, kind].append(label)
            labels[num, in_q, kind].append(label)
    return labels


def ordered_clauses(tree: Tree) -> list[tuple]:
    items = []
    for c in tree.clauses:
        idxs = tree.span(c, hidden=False) or [c]
        items.append((c, idxs))
    for c in tree.hidden:
        idxs = tree.span(c, hidden=True)
        if idxs:
            items.append((("hidden", c), idxs))
    return sorted(items, key=lambda item: min(item[1]))


def surface(tree: Tree, idxs: list[int], offsets: list[int], shown: dict[int, str]) -> str:
    out, last = "", 0
    for i in idxs:
        if last and any(tree.token(k).rel != "punct" for k in range(last + 1, i)):
            out += " … "
        elif last and offsets[i - 1] > offsets[last - 1] + len(tree.token(last).form):
            out += " "
        out += shown.get(i, tree.token(i).form)
        last = i
    return out


def role(unit: Unit, tree: Tree, key) -> str:
    if isinstance(key, tuple):
        return "advcl"
    if tree.token(key).head:
        return tree.token(key).rel
    return "label" if unit.label else "main"


def parent_key(tree: Tree, key):
    if isinstance(key, tuple):
        return key[1]
    head = tree.token(key).head
    return tree.unit_of(head) if head else None


def _token_maps(
    unit: Unit,
    tree: Tree,
    tok_lines: list[int],
    labels: Placeholders,
) -> tuple[dict[int, str], set[int]]:
    tok_code_label: dict[int, str] = {}
    tok_is_url: set[int] = set()
    scope, other = (None, None) if unit.kind == "cell" else (unit.alone, not unit.alone)
    for i, t in enumerate(tree.tokens, 1):
        parts = PLACEHOLDER.split(t.form)
        for k in range(1, len(parts), 2):
            queue = labels.get((tok_lines[i - 1], scope, parts[k])) or labels.get((tok_lines[i - 1], other, parts[k]))
            label = queue.popleft() if queue else None
            if label == "link":
                tok_is_url.add(i)
            elif label:
                parts[k] = label
                tok_code_label[i] = "".join(parts)
    return tok_code_label, tok_is_url


def _clause_heads(
    tree: Tree,
    idxs: list[int],
    tok_code_label: dict[int, str],
    tok_is_url: set[int],
) -> tuple[str, list[dict]]:
    display_forms = []
    ud_heads = []
    for i in idxs:
        t = tree.token(i)
        if i in tok_code_label:
            lbl = tok_code_label[i]
            display_forms.append(lbl)
            if t.upos in ("NOUN", "PROPN") and t.rel not in HEAD_SKIP_RELS:
                key = norm_hyphen(lbl)
                ud_heads.append({
                    "key": key, "lemma": key, "upos": t.upos,
                    "is_code": True, "form": norm_hyphen(lbl.replace("`", "")),
                })
        elif i in tok_is_url:
            display_forms.append(t.form)
        else:
            display_forms.append(t.form)
            if t.upos in ("NOUN", "PROPN") and t.rel not in HEAD_SKIP_RELS and any(ch.isalnum() for ch in t.lemma):
                key = norm_hyphen(t.lemma)
                ud_heads.append({
                    "key": key, "lemma": key, "upos": t.upos,
                    "is_code": False, "form": norm_hyphen(t.form),
                })
    return " ".join(display_forms), ud_heads


def _unit_token_lines(unit: Unit, tree: Tree) -> list[int]:
    if len(unit.spans) <= 1:
        return [unit.line] * len(tree.tokens)
    starts, pos = [], 0
    for _, part in unit.spans:
        starts.append(pos)
        pos += len(part) + 1
    return [unit.spans[bisect.bisect_right(starts, off) - 1][0] for off in tree.offsets(unit.text)]


def extract_clauses(markdown: str, parsed_units: list[Unit], trees: list[Tree]) -> list[dict]:
    labels = line_placeholders(markdown)
    clauses = []
    for unit, tree in zip(parsed_units, trees):
        tok_lines = _unit_token_lines(unit, tree)
        tok_code_label, tok_is_url = _token_maps(unit, tree, tok_lines, labels)
        ordered, offsets = ordered_clauses(tree), tree.offsets(unit.text)
        numbers = {key: n for n, (key, _) in enumerate(ordered, len(clauses))}
        for key, idxs in ordered:
            raw_txt, ud_heads = _clause_heads(tree, idxs, tok_code_label, tok_is_url)
            c_lines = {tok_lines[i - 1] for i in idxs}
            clauses.append({
                "g_idx": len(clauses),
                "line": min(c_lines),
                "lines": c_lines,
                "text": surface(tree, idxs, offsets, tok_code_label),
                "words": len(words(surface(tree, idxs, offsets, {}))),
                "role": role(unit, tree, key),
                "parent": numbers.get(parent_key(tree, key)),
                "norm_text": norm_hyphen(raw_txt),
                "ud_heads": ud_heads,
            })
    return clauses


def line_starts(text: str) -> tuple[list[int], list[int]]:
    starts = []
    lengths = []
    pos = 0
    for ln in text.splitlines(keepends=True):
        starts.append(pos)
        lengths.append(len(ln))
        pos += len(ln)
    if not starts:
        starts.append(0)
        lengths.append(len(text))
    return starts, lengths


def char_to_clause(
    text: str,
    s_ch: int,
    e_ch: int,
    clauses: list[dict],
    l_starts: list[int],
    l_lengths: list[int],
) -> int:
    if not clauses:
        return 0
    line_no = bisect.bisect_right(l_starts, s_ch)
    on_line = [c for c in clauses if line_no in c.get("lines", (c["line"],))]
    if not on_line:
        return min(clauses, key=lambda c: min(abs(ln - line_no) for ln in c.get("lines", (c["line"],))))["g_idx"]
    if len(on_line) == 1:
        return on_line[0]["g_idx"]
    m_norm = norm_hyphen(text[s_ch:e_ch])
    matched = []
    if m_norm:
        pat = re.compile(rf"(?<!\w){re.escape(m_norm)}(?!\w)")
        matched = [c for c in on_line if pat.search(c["norm_text"])]
    if len(matched) == 1:
        return matched[0]["g_idx"]
    candidates = matched if matched else on_line
    line_idx = max(0, min(line_no - 1, len(l_starts) - 1))
    rel_pos = max(0.0, min(1.0, (s_ch - l_starts[line_idx]) / max(1, l_lengths[line_idx])))
    best_i = min(range(len(candidates)), key=lambda idx: abs((idx + 0.5) / len(candidates) - rel_pos))
    return candidates[best_i]["g_idx"]


def is_date_or_num(s: str) -> bool:
    low = s.lower().strip()
    if not low:
        return True
    toks = re.findall(r"[a-z]+", low)
    if not toks or all(t in MONTH_TOKENS or len(t) <= 1 for t in toks):
        return True
    stripped = re.sub(r"[\d\s/\-.:,%+]", "", low)
    return not re.findall(r"[a-z]{2,}", stripped)


def code_spans(text: str) -> list[tuple[int, int, str]]:
    spans = []
    for m in CODE.finditer(text):
        inner = " ".join(m.group(0)[1:-1].split())
        spans.append((m.start(), m.end(), f"`{norm_hyphen(inner)}`"))
    return spans


def partition_by_code(mentions: list[dict], distinct_codes: list[str]) -> list[list[dict]]:
    if len(distinct_codes) < 2:
        return [mentions]
    partitions: dict[str, list[dict]] = {lbl: [] for lbl in distinct_codes}
    last_code = distinct_codes[0]
    for m in sorted(mentions, key=lambda item: item["s"]):
        if m["code"] is not None:
            last_code = m["code"]
        partitions[last_code].append(m)
    return [pts for pts in partitions.values() if pts]


def _keep_subcluster(sub: list[dict]) -> list[dict] | None:
    kept = [m for m in sub if m["norm"] not in SPEAKER_PRONS]
    if not kept or all(m["norm"] in ALL_PRONS for m in kept):
        return None
    non_prons = [m for m in kept if m["norm"] not in ALL_PRONS]
    if non_prons and all(is_date_or_num(m["str"]) for m in non_prons):
        return None
    return kept


def clean_clusters(text: str, coref_data: dict) -> list[list[dict]]:
    c_spans = code_spans(text)
    cleaned = []
    for c_chars, c_strs in zip(coref_data.get("clusters_char", []), coref_data.get("clusters_str", [])):
        mentions = []
        distinct_codes = []
        for (s, e), m_str in zip(c_chars, c_strs):
            ov_codes = [lbl for cs, ce, lbl in c_spans if max(s, cs) < min(e, ce)]
            code_lbl = ov_codes[0] if len(set(ov_codes)) == 1 else None
            distinct_codes.extend(lbl for lbl in ov_codes if lbl not in distinct_codes)
            mentions.append({"s": s, "e": e, "str": m_str, "norm": norm_hyphen(m_str), "code": code_lbl})
        for sub in partition_by_code(mentions, distinct_codes):
            kept = _keep_subcluster(sub)
            if kept:
                cleaned.append(kept)
    return cleaned


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def is_generic_head(head: dict, common: set[str] | None = None) -> bool:
    if head["is_code"] or head["upos"] == "PROPN":
        return False
    return head["lemma"] in SHELL_NOUNS


def code_key(mention: dict, heads: list[dict]) -> str | None:
    keys = [h["key"] for h in heads if mention["code"] and mention["code"] in h["key"] and h["key"] in mention["norm"]]
    return max(keys, default=mention["code"], key=len)


def match_anchors(m_clauses: list[tuple[int, dict]], clauses: list[dict], common: set[str]) -> list[tuple[str, str]]:
    anchors: list[tuple[str, str]] = []
    for g, m in m_clauses:
        if m["norm"] in ALL_PRONS:
            continue
        if m["code"]:
            anchors.append(("code", m["code"]))
            continue
        for hp in HYPHEN_PAT.findall(m["norm"]):
            anchors.append(("hyph", hp))
        m_words = set(re.findall(r"[a-z0-9_-]+", m["norm"]))
        cand_heads = [
            h for h in clauses[g]["ud_heads"]
            if h["key"] in m_words or h["form"] in m_words or h["key"] in m["norm"]
        ]
        if cand_heads:
            cand_heads.sort(key=lambda h: (
                0 if (h["is_code"] or h["upos"] == "PROPN") else 1,
                0 if h["lemma"] not in common else 1,
            ))
            best_h = cand_heads[0]
            if not is_generic_head(best_h, common):
                anchors.append(("ud", best_h["key"]))
    return anchors


def _link_cluster(
    ck: str,
    anchors: list[tuple[str, str]],
    uf: UnionFind,
    node_occ: dict[str, list[int]],
    anchored_ud_keys: set[str],
    anchor_to_cnode: dict[str, str],
) -> None:
    for kind, val in anchors:
        if kind in ("code", "ud"):
            uk = f"u:{val}"
            if uk in node_occ:
                uf.union(ck, uk)
                anchored_ud_keys.add(uk)
        anchor_key = f"{kind}:{val}"
        if anchor_key in anchor_to_cnode:
            uf.union(ck, anchor_to_cnode[anchor_key])
        else:
            anchor_to_cnode[anchor_key] = ck


def build_occurrences(
    text: str,
    clauses: list[dict],
    coref_data: dict | None,
    common: set[str],
) -> dict[str, list[int]]:
    if coref_data is None:
        occ: dict[str, list[int]] = defaultdict(list)
        for c in clauses:
            for h in c["ud_heads"]:
                if not is_generic_head(h, common):
                    occ[h["key"]].append(c["g_idx"])
        return dict(occ)
    l_starts, l_lengths = line_starts(text)
    uf = UnionFind()
    node_occ: dict[str, list[int]] = defaultdict(list)
    node_label: dict[str, str] = {}
    ud_meta: dict[str, dict] = {}
    anchored_ud_keys: set[str] = set()
    anchor_to_cnode: dict[str, str] = {}
    for c in clauses:
        for h in c["ud_heads"]:
            uk = f"u:{h['key']}"
            node_occ[uk].append(c["g_idx"])
            node_label.setdefault(uk, h["key"])
            ud_meta.setdefault(uk, h)
    for idx, mentions in enumerate(clean_clusters(text, coref_data)):
        ck = f"c:{idx}"
        m_clauses = []
        for m in mentions:
            g = char_to_clause(text, m["s"], m["e"], clauses, l_starts, l_lengths)
            m["code"] = code_key(m, clauses[g]["ud_heads"]) if clauses else m["code"]
            m_clauses.append((g, m))
            node_occ[ck].append(g)
        non_p = [m for m in mentions if m["norm"] not in ALL_PRONS]
        node_label[ck] = (non_p[0]["code"] or non_p[0]["norm"]) if non_p else mentions[0]["norm"]
        _link_cluster(ck, match_anchors(m_clauses, clauses, common), uf, node_occ, anchored_ud_keys, anchor_to_cnode)
    return _collect_merged(uf, node_occ, node_label, ud_meta, anchored_ud_keys, common)


def _collect_merged(
    uf: UnionFind,
    node_occ: dict[str, list[int]],
    node_label: dict[str, str],
    ud_meta: dict[str, dict],
    anchored_ud_keys: set[str],
    common: set[str],
) -> dict[str, list[int]]:
    merged_occ: dict[str, list[int]] = defaultdict(list)
    merged_labels: dict[str, list[str]] = defaultdict(list)
    for node, occ_list in node_occ.items():
        if node.startswith("u:") and node not in anchored_ud_keys and is_generic_head(ud_meta[node], common):
            continue
        root = uf.find(node)
        merged_occ[root].extend(occ_list)
        merged_labels[root].append(node_label[node])
    final_occ: dict[str, list[int]] = {}
    for root, occ_list in merged_occ.items():
        labels = merged_labels[root]
        ud_lbls = [lbl for lbl in labels if not lbl.startswith("c:")]
        lbl = min(ud_lbls, key=len) if ud_lbls else labels[0]
        if lbl in final_occ:
            lbl = f"{lbl}#{root}"
        final_occ[lbl] = occ_list
    return final_occ


def clause_list(clauses: list[dict], topics: list[dict]) -> list[dict]:
    return [{**{key: c[key] for key in ("line", "role", "words", "parent", "text")},
             "topics": [tp["label"] for tp in topics if c["g_idx"] in tp["occ"]]} for c in clauses]


def topic_stats(occ_by_topic: dict[str, list[int]], clauses: list[dict], source: str) -> dict:
    topics = []
    all_gaps = []
    for label, raw_occ in occ_by_topic.items():
        uniq = sorted(set(raw_occ))
        if len(uniq) < 2:
            continue
        gaps = [b - a for a, b in itertools.pairwise(uniq)]
        all_gaps.extend(gaps)
        occ_lines = [clauses[i]["line"] for i in uniq]
        topics.append({
            "label": label,
            "occ": uniq,
            "first": uniq[0],
            "last": uniq[-1],
            "lines": occ_lines,
            "first_line": occ_lines[0],
            "last_line": occ_lines[-1],
            "mean_gap": round(sum(gaps) / len(gaps), 2),
        })
    topics.sort(key=lambda tp: (-(tp["last"] - tp["first"]), tp["first"], tp["label"]))
    live = [0] * len(clauses)
    for tp in topics:
        for i in range(tp["first"], tp["last"] + 1):
            live[i] += 1
    peak_live = max(live, default=0)
    peak_idx = live.index(peak_live) if peak_live > 0 else -1
    return {
        "peak_live": peak_live,
        "peak_line": clauses[peak_idx]["line"] if peak_idx >= 0 else None,
        "peak_topics": [tp["label"] for tp in topics if tp["first"] <= peak_idx <= tp["last"]] if peak_idx >= 0 else [],
        "topic_jump": round(sum(all_gaps) / len(all_gaps), 2) if all_gaps else 0.0,
        "topics_count": len(topics),
        "live_work": sum(tp["last"] - tp["first"] for tp in topics),
        "clauses": len(clauses),
        "live": live,
        "source": source,
        "topics": topics,
    }


def analyze(
    markdown: str,
    parsed_units: list[Unit],
    trees: list[Tree],
    coref_data: dict | None,
    common: set[str],
) -> tuple[dict, list[dict]]:
    clauses = extract_clauses(markdown, parsed_units, trees)
    source = "hybrid" if coref_data is not None else "ud"
    occ = build_occurrences(markdown, clauses, coref_data, common)
    stats = topic_stats(occ, clauses, source)
    return stats, clause_list(clauses, stats["topics"])
