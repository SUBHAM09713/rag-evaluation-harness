import json
import re

import numpy as np

from rageval import detectors as D
from rageval.copilot import CITE, TESTSET, abstained, correct
from rageval.metaeval import best_threshold


def test_lexical_scores_unsupported_words():
    items = [{"context": "The hostel fee is Rs. 75,000 per year.", "query": "fee?", "output": "The hostel fee is 75,000."},
             {"context": "The hostel fee is Rs. 75,000 per year.", "query": "fee?", "output": "Fee is 90,000 including laundry."}]
    s = D.Lexical().score(items)
    assert s[0] == 0 and s[1] > 0.5


def test_sentences_and_content_words():
    assert D.sentences("First claim here. Second claim is this.\n- a bullet point item") == \
        ["First claim here.", "Second claim is this.", "a bullet point item"]
    assert "students" not in D.content_words("Students pay fees") and "student" in D.content_words("Students pay")


def test_refusal_detection():
    assert abstained("I couldn't find that in the college documents I have.")
    assert abstained("The documents do not mention a library fine.")
    assert abstained("I can only answer questions about the college documents.")
    assert not abstained("You need 75% attendance [1].")


def test_testset_keys_are_valid_and_match_ideal_answers():
    ideal = {"What is the minimum attendance needed to write the end-semester exam?": "At least 75% attendance [1].",
             "My CGPA is 8.0. What is my percentage?": "8.0 x 9.5 = 76%.",
             "Can I bring my smart watch into the exam hall?": "No, smart watches are not allowed.",
             "What is the highest grade I can get in a supplementary exam?": "The highest grade is A.",
             "I scored 22 out of 60 in the end-semester exam but 38 out of 40 in internals. Did I pass?":
                 "No. You need at least 24 out of 60 in the end-semester exam, so you did not pass."}
    by_q = {x["question"]: x for x in TESTSET}
    for q, a in ideal.items():
        assert correct(by_q[q], CITE.sub("", a)), q
    assert not correct(by_q["What is the highest grade I can get in a supplementary exam?"], "You can get an A+.")
    for x in TESTSET:
        for k in x["keys"]:
            re.compile(k)
    assert len({x["id"] for x in TESTSET}) == len(TESTSET) == 80


def test_threshold_picks_the_separating_value():
    y = np.array([0] * 50 + [1] * 50)
    s = np.r_[np.linspace(0, 0.4, 50), np.linspace(0.6, 1, 50)]
    t = best_threshold(y, s)
    assert 0.4 <= t <= 0.6


def test_correcting_a_false_premise_is_not_a_refusal():
    from rageval.copilot import TESTSET
    it = next(x for x in TESTSET if "25% fee concession" in x["question"])
    ans = "You can apply for a 50% fee concession before 31 August. There is no mention of a 25% fee concession."
    assert abstained(ans) and correct(it, ans)
    assert abstained("No, there is no explicit mention of a dress code in the provided documents.")
