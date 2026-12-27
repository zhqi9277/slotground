"""Regression checks for executable search, outcome comparison and data separation."""

import sqlite3

import pytest
from confirm import check
from multiwoz import database, execute, make_row
from mw_models import MW, measure
from rank import featurize
from selection import read


@pytest.mark.parametrize(
    "domain,count", [("hotel", 33), ("restaurant", 110), ("attraction", 79), ("train", 2828)]
)
def test_tables(domain, count):
    status, rows = execute(domain, {})
    assert status == "ok" and len(rows) == count
    assert database(domain).execute("PRAGMA query_only").fetchone()[0] == 1
    with pytest.raises(sqlite3.OperationalError):
        database(domain).execute("CREATE TABLE verification_only(n)")


def test_contract():
    assert execute("hotel", {"area": "dontcare"}) == execute("hotel", {})
    assert execute("restaurant", {"name": "O'Neill"}) == ("ok", set())
    for d, a in [
        ("hotel", {"train": "no"}),
        ("train", {"leaveat": "36:90"}),
        ("train", {"day": 2}),
        ("book_hotel", {}),
    ]:
        assert execute(d, a) == ("invalid", set())
    rowid, leave, arrive = (
        database("train").execute("SELECT rowid,leaveAt,arriveBy FROM train LIMIT 1").fetchone()
    )
    assert rowid not in execute("train", {"leaveat": leave})[1]
    assert rowid not in execute("train", {"arriveby": arrive})[1]


def test_record_identity():
    db = database("restaurant")
    names = [
        n[0]
        for n in db.execute("SELECT name FROM restaurant GROUP BY name HAVING count(*)=1 LIMIT 2")
    ]
    ref = execute("restaurant", {"name": names[0]})[1]
    m, res = measure("restaurant", {"name": names[1]}, {"name": names[0]}, ref)
    assert len(res) == len(ref) == 1 and not m["result_equal"]
    m, _ = measure("restaurant", {"name": "no such venue"}, {"name": "absent"}, set())
    assert m["both_empty"] == 1 and not m["correct_nonempty"]


def test_input_and_text_variant(monkeypatch):
    import rank

    q = read(MW / "dev.inputs.json")[0]
    r = make_row(q)

    def forbidden(*args):
        raise AssertionError("text scorer issued a probe")

    monkeypatch.setattr(rank, "execute", forbidden)
    _, x, results = featurize(q, r, False)
    assert x.shape[1] == 142 and not results


def test_protocol():
    run = MW / "deduplicated"
    check(run)
    assert not any(read(run / "COHORT.json")["dev_test_overlap"].values())
    assert all(
        set(item) == {"id", "dialogue", "domain", "turns"}
        for item in read(run / "test.inputs.json")
    )
    assert read(run / "SEALED.json")["utc"] < read(run / "RESULTS.json")["utc"]
