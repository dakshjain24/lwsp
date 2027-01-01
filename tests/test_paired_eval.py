import httpx
import pytest

from examples.paired_eval import compare, gate, score, validate

CASES = [
    {"id": "1", "prompt": "Queue?", "answer": "D", "group": "target"},
    {"id": "2", "prompt": "Name a color.", "contains": "blue", "group": "control"},
    {"id": "3", "prompt": "1+1?", "answer": "2", "group": "control"},
]


def make_report(ref, answers):
    replies = iter(answers)

    def endpoint(request):
        assert request.headers["X-LWSP-Require-Snapshot"] == ref
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": next(replies)}}]},
            headers={"X-LWSP-Snapshot": ref},
        )

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(endpoint)) as c:
        return score(c, "test", ref, CASES)


def test_equal_net_score_can_hide_regressions():
    base = make_report("#0", ["B", "BLUE sky", "3"])
    edited = make_report("#1", ["D\n", "red", "2"])
    edited["results"].reverse()
    g = compare(base, edited)
    assert g["control"]["losses"] == ["2"]
    assert g["control"]["wins"] == ["3"]
    assert g["target"]["wins"] == ["1"]
    assert len(gate(g, "target", 10, 3, 5)) == 1
    assert not gate(g, "target", 10, 3, 50)


@pytest.mark.parametrize("ref", [None, "#2"])
def test_snapshot_required(ref):
    def endpoint(request):
        return httpx.Response(200, headers={"X-LWSP-Snapshot": ref} if ref else {})

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(endpoint)) as c:
        with pytest.raises(RuntimeError, match="Expected snapshot"):
            score(c, "test", "#1", CASES)


def test_incompatible_suites():
    base = make_report("#0", ["A", "blue", "2"])
    edit = make_report("#1", ["A", "blue", "2"])
    edit["results"].pop()
    with pytest.raises(ValueError, match="Missing cases"):
        compare(base, edit)
    edit["results"][0]["case"] = dict(CASES[0], prompt="Different?")
    with pytest.raises(ValueError, match="Changed"):
        compare(base, edit)
    for invalid in (
        [],
        CASES + CASES,
        [dict(CASES[0], contains="a")],
        [dict(CASES[0], max_tokens=0)],
    ):
        with pytest.raises(ValueError):
            validate(invalid)
