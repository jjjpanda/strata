from collections import defaultdict
from dataclasses import dataclass

import spacy
from spacy.tokens import Doc
from spacy.util import compile_infix_regex

MODEL = "en_core_web_sm"
RELS = {"dobj": "obj", "dative": "iobj", "nsubjpass": "nsubj", "csubjpass": "csubj", "auxpass": "aux", "relcl": "acl"}
PREDICATES = {"attr", "acomp"}
SUBJECTS = {"nsubj", "nsubjpass"}
CLAUSE = {"advcl", "ccomp", "csubj", "acl", "parataxis"}
BARE_VERBS = {"help", "let", "make"}
BRACKETS = str.maketrans("[]{}", "()()")


@dataclass
class Token:
    form: str
    lemma: str
    upos: str
    head: int
    rel: str


@dataclass
class Tree:
    tokens: list[Token]

    def __post_init__(self):
        self.kids = defaultdict(list)
        for i, t in enumerate(self.tokens, 1):
            self.kids[t.head].append(i)
        self.clauses = [i for i in range(1, len(self.tokens) + 1) if self.is_clause(i)]
        self.owner = {i: self.clause_of(i) for i in range(1, len(self.tokens) + 1)}
        self.hidden = {c: m for c in self.clauses if self.token(c).rel == "conj" and not self.marked(self.token(c).head)
                       for m in self.kids[c] if m < c and self.token(m).rel == "mark" and self.token(m).upos == "SCONJ"}

    def token(self, i: int) -> Token:
        return self.tokens[i - 1]

    def is_clause(self, i: int) -> bool:
        t = self.token(i)
        if t.head == 0 or t.rel in CLAUSE:
            return True
        return t.rel == "conj" and (t.upos in ("VERB", "AUX") or any(self.token(k).rel in ("nsubj", "cop") for k in self.kids[i]))

    def marked(self, i: int) -> bool:
        return marked(self.tokens, i)

    def clause_of(self, i: int) -> int:
        while i and not self.is_clause(i):
            i = self.token(i).head
        return i

    def unit_of(self, i: int):
        clause = self.owner[i]
        return ("hidden", clause) if self.hidden.get(clause, clause) <= i < clause else clause

    def offsets(self, sentence: str) -> list[int]:
        out, at = [], 0
        for token in self.tokens:
            found = sentence.find(token.form, at)
            out.append(found if found >= 0 else at)
            at = out[-1] + len(token.form) if found >= 0 else at
        return out

    def count(self) -> int:
        return len(self.clauses) + len(self.hidden)

    def span(self, clause: int, hidden: bool = False) -> list[int]:
        start = self.hidden.get(clause, clause + 1)
        return [i for i, c in self.owner.items()
                if c == clause and self.token(i).rel != "punct" and (start <= i < clause) == hidden]

    def parent(self, clause: int) -> int:
        return self.owner.get(self.token(clause).head, 0)

    def anchor(self, i: int) -> int:
        t = self.token(i)
        if t.rel != "conj":
            return t.head
        return max((k for k in self.kids[t.head] if k < i and self.token(k).rel == "conj"), default=t.head)

    def gap(self) -> tuple[int, str, str]:
        pairs = [(abs(i - self.anchor(i)), t.form, self.token(self.anchor(i)).form)
                 for i, t in enumerate(self.tokens, 1) if t.head and t.rel != "punct"]
        return max(pairs, default=(0, "", ""), key=lambda p: p[0])

    def split_point(self) -> str:
        starts = sorted([min(self.span(c), default=c) for c in self.clauses] + list(self.hidden.values()))
        if len(starts) < 2:
            return ""
        return " ".join(t.form for t in self.tokens[starts[1] - 1:starts[1] + 3])

    def diagram(self) -> str:
        rows = []

        def walk(clause: int, depth: int):
            text = " ".join(self.token(i).form for i in self.span(clause))
            rows.append(f"{'  ' * depth}└ {text}  ({'main' if depth == 0 else self.token(clause).rel})")
            if clause in self.hidden:
                rows.append(f"{'  ' * (depth + 1)}└ {' '.join(self.token(i).form for i in self.span(clause, True))}  (advcl)")
            for child in sorted((c for c in self.clauses if c != clause and self.parent(c) == clause),
                                key=lambda c: min(self.span(c), default=c)):
                walk(child, depth + 1)

        for root in (c for c in self.clauses if self.token(c).head == 0):
            walk(root, 0)
        return "\n".join(rows)


def lift(tokens: list[Token], child: int, rel: str, old_rel: str) -> None:
    old = tokens[child - 1].head
    tokens[child - 1].head, tokens[child - 1].rel = tokens[old - 1].head, rel
    for token in tokens:
        if token.head == old:
            token.head = child
    tokens[old - 1].head, tokens[old - 1].rel = child, old_rel


def clausal(tokens: list[Token], i: int) -> bool:
    return tokens[i - 1].upos in ("VERB", "AUX") or any(t.head == i and t.rel in SUBJECTS | {"cop"} for t in tokens)


def lift_lets(tokens: list[Token]) -> None:
    for i, t in enumerate(tokens, 1):
        if t.rel == "ccomp" and 0 < t.head < i and tokens[t.head - 1].form.lower() == "let":
            us = tokens[t.head]
            if us.form.lower() in ("'s", "\u2019s") and us.head in (t.head, i):
                lift(tokens, i, tokens[t.head - 1].rel, "aux")


def lift_complement(tokens: list[Token], i: int) -> None:
    prep = tokens[tokens[i - 1].head - 1]
    clause = tokens[i - 1].rel == "pcomp" and clausal(tokens, i)
    outer = "root" if not prep.head else prep.rel if prep.rel != "prep" else "obl"
    lift(tokens, i, "advcl" if clause and outer not in ("root", "conj") else outer, "mark" if clause else "case")


def front(tokens: list[Token], i: int) -> None:
    root = next(k for k, t in enumerate(tokens, 1) if t.head == 0)
    head = tokens[i - 1].head
    if i < root and (head == root or (tokens[head - 1].rel, tokens[head - 1].head) == ("parataxis", root)):
        moved = [k for k, t in enumerate(tokens, 1) if k == root or (t.rel, t.head) == ("parataxis", root)]
        for c, t in enumerate(tokens[i:root - 1], i + 1):
            if (t.rel, t.head) == ("cc", i) and not join_target(tokens, c, i):
                t.head = next(k for k in moved if k > c)
        for k in moved:
            tokens[k - 1].head, tokens[k - 1].rel = i, "parataxis"
        tokens[i - 1].head, tokens[i - 1].rel = 0, "root"


def sequence(tokens: list[Token], i: int) -> None:
    head = tokens[i - 1].head
    comma = max((k for k, t in enumerate(tokens[:i], 1) if t.form == ","), default=0)
    between = tokens[comma:i - 1]
    if 0 < head < comma and clausal(tokens, head) and clausal(tokens, i) and all(t.upos == "ADV" or t.head == i for t in between):
        tokens[i - 1].rel = "conj"
        for t in between:
            t.head = i


def marked(tokens: list[Token], i: int) -> bool:
    return any(t.head == i and (t.rel == "mark" or t.upos == "SCONJ") for t in tokens[:i - 1])


def bare_comp(tokens: list[Token], i: int) -> int:
    comp = 0
    for k, t in enumerate(tokens[i:], i + 1):
        if t.head != i or t.rel not in ("ccomp", "xcomp") or marked(tokens, k):
            continue
        if t.rel == "ccomp":
            return k
        if t.upos == "VERB" and t.form.lower() == t.lemma and not any(c.head == k and c.upos == "PART" for c in tokens[i:k - 1]):
            comp = k
    return comp


def promote(tokens: list[Token], i: int) -> None:
    head = tokens[i - 1].head
    if head and not marked(tokens, head) and marked(tokens, i):
        comp = bare_comp(tokens, i)
        if comp:
            tokens[comp - 1].head, tokens[comp - 1].rel = head, "conj"
            tokens[i - 1].head, tokens[i - 1].rel = comp, "advcl"


def attach_subord(tokens: list[Token], i: int, head: int, second: int) -> None:
    stays = tokens[second - 1].lemma in BARE_VERBS or not bare_comp(tokens, second)
    if stays and not marked(tokens, head) and marked(tokens, second):
        prev = max((k for k, t in enumerate(tokens[head:i - 1], head + 1)
                    if t.rel == "advcl" and t.head == head and marked(tokens, k)), default=0)
        if prev:
            tokens[second - 1].head = prev


def join_target(tokens: list[Token], i: int, head: int) -> int:
    return next((k for k, t in enumerate(tokens[i:], i + 1) if t.rel == "conj" and t.head == head), 0)


def join_condition(tokens: list[Token], i: int, head: int) -> int:
    marker = next((t for t in tokens[i:] if t.rel != "punct"), None)
    if not marker or marker.head <= i or (marker.rel != "mark" and marker.upos != "SCONJ"):
        return 0
    clause = marker.head
    condition = tokens[clause - 1]
    if condition.head != head or condition.rel not in ("conj", "advcl") or marked(tokens, head):
        return 0
    step = join_target(tokens, clause, head) if condition.rel == "conj" else 0
    step = step or join_target(tokens, clause, clause)
    if not step or not clausal(tokens, step) or marked(tokens, step):
        return 0
    boundary = next((t for t in reversed(tokens[clause:step - 1]) if t.form == "," or t.rel == "cc"), None)
    if not boundary or boundary.form != ",":
        return 0
    tokens[step - 1].head = head
    condition.head, condition.rel = step, "advcl"
    return clause


def join_advcl(tokens: list[Token], i: int, cc: Token, first: Token) -> int:
    if marked(tokens, cc.head):
        second = next((k for k, t in enumerate(tokens[i:], i + 1)
                       if t.rel == "advcl" and t.head in (first.head, cc.head)), 0)
        if second:
            tokens[second - 1].head, tokens[second - 1].rel = cc.head, "conj"
        return second
    return first.head if first.head > i else 0


def join(tokens: list[Token], i: int) -> None:
    cc, first = tokens[i - 1], tokens[tokens[i - 1].head - 1]
    if i < cc.head:
        return
    condition = join_condition(tokens, i, cc.head)
    if condition:
        cc.head = condition
        return
    second = join_target(tokens, i, cc.head)
    if second:
        attach_subord(tokens, i, cc.head, second)
    elif first.rel == "advcl":
        second = join_advcl(tokens, i, cc, first)
    if not second and 0 < first.head < i:
        second = join_target(tokens, i, first.head)
    cc.head = second or cc.head


def merge_bare(tokens: list[Token], i: int) -> None:
    t = tokens[i - 1]
    if not 0 < t.head < i or tokens[t.head - 1].lemma not in BARE_VERBS or marked(tokens, i):
        return
    helpers = [k for k in tokens if k.head == i and k.rel in ("aux", "cop") and k.upos != "PART"]
    if not helpers and (t.upos == "ADJ" or (t.upos == "VERB" and t.form.lower() == t.lemma)):
        t.rel = "xcomp"


def to_ud(tokens: list[Token]) -> list[Token]:
    for i, t in enumerate(tokens, 1):
        head = tokens[t.head - 1]
        if t.rel in PREDICATES and head.lemma == "be":
            lift(tokens, i, head.rel, "cop")
    lift_lets(tokens)
    for i, t in enumerate(tokens, 1):
        if t.rel in ("pobj", "pcomp") and t.head:
            lift_complement(tokens, i)
    for i in range(len(tokens), 0, -1):
        if tokens[i - 1].rel == "ccomp":
            front(tokens, i)
    for i, t in enumerate(tokens, 1):
        if t.rel in ("dep", "conj"):
            sequence(tokens, i)
    for i, t in enumerate(tokens, 1):
        if t.rel == "cc":
            join(tokens, i)
        t.rel = RELS.get(t.rel, t.rel)
    for i, t in enumerate(tokens, 1):
        if t.rel == "conj":
            promote(tokens, i)
    for i, t in enumerate(tokens, 1):
        if t.rel == "ccomp":
            merge_bare(tokens, i)
    return tokens


class Parser:
    def __init__(self, model: str = MODEL):
        self.nlp = spacy.load(model, exclude=["ner", "senter"])
        infixes = [rule.replace("(?:-|", "(?:") for rule in self.nlp.Defaults.infixes]
        self.nlp.tokenizer.infix_finditer = compile_infix_regex(infixes).finditer

    def doc(self, sentence: str) -> Doc:
        doc = self.nlp.make_doc(sentence.translate(BRACKETS))
        for token in doc:
            token.is_sent_start = token.i == 0
        return doc

    def parse(self, sentences: list[str]) -> list[Tree]:
        texts = [" ".join(sentence.split()) for sentence in sentences]
        return [Tree(to_ud([Token(text[t.idx:t.idx + len(t)], t.lemma_.lower(), t.pos_, 0 if t.head.i == t.i else t.head.i + 1, t.dep_.lower())
                            for t in doc]))
                for text, doc in zip(texts, self.nlp.pipe(map(self.doc, texts)))]
