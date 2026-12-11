import pytest

from aiscience.data.clean import clean_abstract, is_review_title


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        # plain prose is untouched
        ("We study things. It works well.", "We study things. It works well."),
        # inline math -> placeholder, LaTeX commands dropped, text commands keep their text
        ("Blackwell $Q$-learning for $n$ arms.", "Blackwell 0 -learning for 0 arms."),
        ("An \\emph{exact} bound.", "An exact bound."),
        # a short availability sentence with a URL goes; a URL in a long sentence goes alone
        ("We propose X. Code is available at https://github.com/a/b.", "We propose X."),
        (
            "Our method, implemented in DSPy at https://github.com/stanfordnlp/dspy and tested "
            "on many benchmarks across tasks, domains, languages and model sizes, improves "
            "results in nearly every setting that we evaluated.",
            "Our method, implemented in DSPy at and tested on many benchmarks across tasks, "
            "domains, languages and model sizes, improves results in nearly every setting "
            "that we evaluated.",
        ),
        # decimal points after a space are not punctuation to re-attach
        ("Mortality fell (P < .001).", "Mortality fell (P < .001)."),
        # publisher and registry boilerplate (PubMed)
        ("Tumours shrank. © 2021 Elsevier Inc. All rights reserved.", "Tumours shrank."),
        ("Tumours shrank. Copyright 2020 Wiley.", "Tumours shrank."),
        ("Trial registration: ClinicalTrials.gov NCT01234567. Tumours shrank.", "Tumours shrank."),
    ],
)
def test_clean_abstract(raw, clean):
    assert clean_abstract(raw) == clean


@pytest.mark.parametrize(
    ("title", "is_review"),
    [
        ("A Survey of Large Language Models", True),
        ("Deep Learning for Code: A Review", True),
        ("A Systematic Literature Review of Test Smells", True),
        ("Position Paper: Benchmarks Are Broken", True),
        ("Reviewer Assignment with Graph Neural Networks", False),
        ("Peer Review Score Prediction", False),
        ("Blackwell Online Learning for MDPs", False),
    ],
)
def test_is_review_title(title, is_review):
    assert is_review_title(title) is is_review


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        (r"a 1.57$\times$ speedup", "a 1.57× speedup"),
        (r"about $\sim$30\% of", "about ~30% of"),
        (r"self-guided$\unicode{x2013}$offering", "self-guided–offering"),
        (r"with $β$ and $-$", "with β and -"),
        (r"R\&D in my\_var", "R&D in my_var"),
        (r"a $5\times5$ grid", "a 0 grid"),  # a real formula keeps the placeholder
    ],
)
def test_symbol_math_and_escapes(raw, clean):
    assert clean_abstract(raw) == clean
