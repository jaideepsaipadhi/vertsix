"""Run by tests/test_vertsix.py: every kind of link, on the page and in Python."""
import time

import numpy as np

import vertsix
from test_page import *                                        # noqa: F401,F403
from test_page import opened, saved_array, table, wait_drawn
from test_vertsix import LINKS, W

for _name in [k for k in globals() if k.startswith("test_")]:
    del globals()[_name]


def test_links(browser, base_url):
    for link, said in LINKS.items():
        link += "&seed=11"
        q = opened(browser, f"{base_url}#{link}")
        wait_drawn(q, said)
        time.sleep(.3)
        got = vertsix.from_link(link)
        assert got.exact == ("draw=grown" not in link)
        if "average" in link:
            assert (saved_array(q) == got.heights).all(), link
            assert np.allclose(table(q.download("btn-avg-mean")), got.mean), link
            assert np.allclose(table(q.download("btn-avg-var")), got.variance), link
        else:
            H = table(q.download("btn-save-heights"))
            there = ~np.isnan(H)
            assert (H == got.heights)[there].all() and there.mean() > .8, link
            T = table(q.download("btn-save-types"))
            assert (np.nan_to_num(T) == got.types).all(), link
        assert not q.errors
        q.page.close()


def test_a_fluctuation_field(browser, base_url):
    link = "v=2&model=dwbc&n=30&draw=fluctuations&seed=11" + W
    q = opened(browser, f"{base_url}#{link}")
    wait_drawn(q, "")
    time.sleep(.5)
    text = q.download("btn-save-heights")
    H, G = vertsix.from_link(link)
    assert (table(text) == H.heights).all()
    assert f"seed {G.seed}" in text
    q.page.close()
