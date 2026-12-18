from rag.bm25 import BM25Index, tokenize


def test_tokenize_lowercases_drops_stopwords_and_strips_plurals():
    assert tokenize("Why does the Transformer use Positional Encodings?") == [
        "transformer", "use", "positional", "encoding",
    ]


def test_tokenize_splits_hyphens_and_keeps_numbers():
    assert tokenize("multi-head attention, h = 8") == ["multi", "head", "attention", "h", "8"]


def test_matching_document_scores_highest():
    index = BM25Index(["apples and oranges", "rockets reach orbit", "bananas ripen slowly"])
    scores = index.scores("rockets orbit")
    assert scores[1] > 0
    assert scores[0] == 0.0
    assert scores[2] == 0.0


def test_unknown_terms_and_empty_query_score_zero():
    index = BM25Index(["apples and oranges"])
    assert index.scores("zebra") == [0.0]
    assert index.scores("") == [0.0]
    assert index.scores("what is the") == [0.0]


def test_empty_corpus_gives_no_scores():
    assert BM25Index([]).scores("anything") == []


def test_rarer_terms_weigh_more_than_common_ones():
    texts = ["common rare", "common filler", "common padding", "common words"]
    scores = BM25Index(texts).scores("common rare")
    assert scores[0] > scores[1]


def test_shorter_document_wins_on_equal_term_frequency():
    texts = ["orchard " + "filler " * 30, "orchard filler"]
    scores = BM25Index(texts).scores("orchard")
    assert scores[1] > scores[0]


def test_repeated_query_terms_do_not_change_scores():
    index = BM25Index(["apples oranges", "rockets orbit"])
    assert index.scores("apples") == index.scores("apples apples apples")