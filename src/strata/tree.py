from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from ufal.udpipe import Model, Pipeline, ProcessingError

MODEL = Path(__file__).parent / "models" / "english-ewt-ud-2.5-191206.udpipe"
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


class Parser:
    def __init__(self, path: Path = MODEL):
        self.model = Model.load(str(path))
        if not self.model:
            raise FileNotFoundError(f"cannot load UDPipe model at {path}")
        self.pipeline = Pipeline(self.model, "tokenizer=presegmented", Pipeline.DEFAULT, Pipeline.DEFAULT, "conllu")

    def parse(self, sentences: list[str]) -> list[Tree]:
        if not sentences:
            return []
        error = ProcessingError()
        conllu = self.pipeline.process("\n".join(sentences), error)
        if error.occurred():
            raise RuntimeError(error.message)
        trees = []
        for block in conllu.strip().split("\n\n"):
            rows = [r.split("\t") for r in block.splitlines() if r[:1].isdigit()]
            trees.append(Tree([Token(c[1], c[2].lower(), c[3], int(c[6]), c[7].split(":")[0]) for c in rows if c[0].isdigit()]))
        if len(trees) != len(sentences):
            raise ValueError(f"parser returned {len(trees)} trees for {len(sentences)} sentences")
        return trees
