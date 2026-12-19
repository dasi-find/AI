import pytest

from scripts.replay_experiment7 import positive_ranks, replay


def test_historical_rank_changes():
    result = replay()
    assert result["queries"] == 30
    assert result["rank"] == {"improved": 8, "unchanged": 17, "worsened": 5}
    assert result["top1"] == {"rule": 15, "llm": 18, "gained": 5, "lost": 2, "net": 3}
    assert result["top5"] == {"rule": 28, "llm": 28, "gained": 1, "lost": 1, "net": 0}


HEADER = "query_id,candidate_id,rank,correct\n"


@pytest.mark.parametrize(
    "rows",
    [
        "",
        "a,a,1,False",
        "a,a,1,True\na,b,2,True",
        "a,a,1,True\na,a,2,True",
        "a,a,1,True\na,b,2,False\nb,b,1,True",
        "a,a,1,True\na,b,1,False\nb,b,1,True\nb,a,2,False",
    ],
)
def test_invalid_global_ranking(tmp_path, rows):
    path = tmp_path / "broken.csv"
    path.write_text(HEADER + rows, encoding="utf-8")
    with pytest.raises(ValueError):
        positive_ranks(path)


def test_different_query_sets(tmp_path):
    for variant, query in [("rule", "a"), ("llm", "b")]:
        path = tmp_path / f"{variant}_visual_text_text_to_image_global.csv"
        path.write_text(HEADER + f"{query},{query},1,True", encoding="utf-8")
    with pytest.raises(ValueError, match="질의 집합"):
        replay(tmp_path)
