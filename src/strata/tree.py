from collections import defaultdict
from dataclasses import dataclass

import spacy
from spacy.tokens import Doc

MODEL = "en_core_web_sm"
RELS = {"dobj": "obj", "dative": "iobj", "nsubjpass": "nsubj", "csubjpass": "csubj", "auxpass": "aux", "relcl": "acl"}
PREDICATES = {"attr", "acomp"}
CLAUSE = {"advcl", "ccomp", "csubj", "acl", "parataxis"}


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
        self.hidden = {c: m for c in self.clauses if self.token(c).rel == "conj"
                       for m in self.kids[c] if m < c and self.token(m).rel == "mark" and self.token(m).upos == "SCONJ"}

    def token(self, i: int) -> Token:
        return self.tokens[i - 1]

    def is_clause(self, i: int) -> bool:
        t = self.token(i)
        if t.head == 0 or t.rel in CLAUSE:
            return True
        return t.rel == "conj" and (t.upos in ("VERB", "AUX") or any(self.token(k).rel in ("nsubj", "cop") for k in self.kids[i]))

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


def to_ud(tokens: list[Token]) -> list[Token]:
    for i, t in enumerate(tokens, 1):
        head = tokens[t.head - 1]
        if t.rel in PREDICATES and head.lemma == "be":
            lift(tokens, i, head.rel, "cop")
    for i, t in enumerate(tokens, 1):
        if t.rel in ("pobj", "pcomp") and t.head:
            prep = tokens[t.head - 1]
            outer = "root" if not prep.head else prep.rel if prep.rel != "prep" else "obl"
            lift(tokens, i, "advcl" if t.rel == "pcomp" and prep.head else outer, "mark" if t.rel == "pcomp" else "case")
    for i, t in enumerate(tokens, 1):
        if t.rel == "ccomp" and i < t.head and tokens[t.head - 1].head == 0:
            main = tokens[t.head - 1]
            main.head, main.rel, t.head, t.rel = i, "parataxis", 0, "root"
    for i, t in enumerate(tokens, 1):
        if t.rel == "cc":
            t.head = next((k for k, o in enumerate(tokens[i:], i + 1) if o.rel == "conj" and o.head == t.head), t.head)
        t.rel = RELS.get(t.rel, t.rel)
    return tokens


class Parser:
    def __init__(self, model: str = MODEL):
        self.nlp = spacy.load(model, exclude=["ner", "senter"])

    def doc(self, sentence: str) -> Doc:
        doc = self.nlp.make_doc(" ".join(sentence.split()))
        for token in doc:
            token.is_sent_start = token.i == 0
        return doc

    def parse(self, sentences: list[str]) -> list[Tree]:
        return [Tree(to_ud([Token(t.text, t.lemma_.lower(), t.pos_, 0 if t.head.i == t.i else t.head.i + 1, t.dep_.lower())
                            for t in doc]))
                for doc in self.nlp.pipe(map(self.doc, sentences))]
