import bm25s
import numpy as np

from mhrag.retrievers.bm25 import tokenize

TEMPLATE_WORDS = frozenset(
    """
    according align also article articles attribute attributed before after between both change changed
    claim claims company compared comparison compare consistency consistent contrast contrasting cover
    covered covering describe described describes describing did different differ discuss discussed
    discusses discussing does do during either entity focus focuses highlight highlighted identify
    identified implies imply inconsistency inconsistent indicate indicated indicates indicating
    individual information later mention mentioned mentions name narrative neither organization person
    portrayal portray portrayed portrays previous publication published publishes regarding related
    remain remained report reported reporting reports same similar similarly specific subsequent suggest
    suggested suggesting suggests was were what when whereas whether which while who whom whose yet
    """.split()
)


def stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    for suffix in ("ing", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[: -len(suffix)]
            break
    return word[:-1] if len(word) > 4 and word.endswith("e") else word


def scale(scores: np.ndarray) -> np.ndarray:
    top = scores.max(initial=0.0)
    return scores / top if top > 0 else scores


class LexicalIndex:
    def __init__(self, texts: list[str], k1: float = 0.9, b: float = 0.75, stemming: bool = True):
        self.stemming = stemming
        self.size = len(texts)
        self.index = bm25s.BM25(k1=k1, b=b)
        self.index.index([self.prepare(tokens) for tokens in tokenize(texts)], show_progress=False)

    def prepare(self, tokens: list[str]) -> list[str]:
        return [stem(token) for token in tokens] if self.stemming else tokens

    def terms(self, text: str, skip_template: bool = True) -> list[str]:
        tokens = tokenize([text])[0]
        if skip_template:
            tokens = [token for token in tokens if token not in TEMPLATE_WORDS]
        return [term for term in self.prepare(tokens) if term in self.index.vocab_dict]

    def scores(self, terms: list[str]) -> np.ndarray:
        return scale(self.index.get_scores(terms)) if terms else np.zeros(self.size)
