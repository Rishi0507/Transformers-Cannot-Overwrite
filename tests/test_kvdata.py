import random

from tco.kvdata import format_answer, make_stream, score

VOCAB = [f"w{i}" for i in range(50)]


def test_stream_answer_is_last_update():
    prompt, ans = make_stream(random.Random(0), VOCAB, 5, 4, 3)
    stream = prompt.split("next line.\n")[1].split("\n\n")[0]
    for k, v in ans.items():
        last = [p.split(": ")[1] for p in stream.strip(" ;").split("; ") if p.split(": ")[0] == k][-1]
        assert last == v
    assert all(stream.count(f"{k}:") == 4 for k in ans)


def test_score_reads_formatted_answers():
    ans = {"red fox": "maple", "blue owl": "cedar"}
    assert score(format_answer(ans), ans) == 1.0
    assert score("The current value of red fox is maple. The current value of blue owl is pine.", ans) == 0.5
    assert score("no answer", ans) == 0.0
