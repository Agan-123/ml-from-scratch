import numpy as np
import pytest

from mlscratch.pagerank import pagerank


def random_links(n=30, seed=0):
    links = (np.random.default_rng(seed).random((n, n)) < 0.1).astype(float)
    np.fill_diagonal(links, 0)
    links[3] = 0  # a page without links
    return links


def test_matches_the_exact_solution():
    links, n = random_links(), 30
    out = links.sum(axis=1)
    chances = np.where(out[:, None] > 0, links / np.maximum(out, 1)[:, None], 1 / n)
    exact = np.linalg.solve(np.eye(n) - 0.85 * chances.T, np.full(n, 0.15 / n))
    np.testing.assert_allclose(pagerank(links), exact, atol=1e-9)


def test_is_the_share_of_time_a_random_reader_spends():
    links, rng = random_links(6, seed=2), np.random.default_rng(0)
    visits, page = np.zeros(6), 0
    for _ in range(60_000):
        targets = np.flatnonzero(links[page])
        page = rng.choice(targets) if len(targets) and rng.random() < 0.85 else rng.integers(6)
        visits[page] += 1
    np.testing.assert_allclose(pagerank(links), visits / visits.sum(), atol=0.01)


def test_adds_up_to_one_even_with_pages_that_link_nowhere():
    assert pagerank(random_links()).sum() == pytest.approx(1)
    np.testing.assert_allclose(pagerank(np.zeros((4, 4))), 0.25)


def test_pages_in_a_ring_are_equal():
    np.testing.assert_allclose(pagerank(np.roll(np.eye(5), 1, axis=1)), 0.2)


def test_one_link_from_a_page_that_matters_beats_two_from_pages_that_do_not():
    links = np.zeros((10, 10))
    links[2:8, 0] = 1  # six pages point to page 0
    links[0, 1] = 1  # and page 0 points to page 1 only
    links[[2, 3], 9] = 1  # page 9 gets two links from pages that nobody points to
    ranks = pagerank(links)
    assert ranks[1] > 2 * ranks[9]


def test_a_heavier_link_passes_on_more():
    ranks = pagerank([[0, 3, 1], [1, 0, 0], [1, 0, 0]])
    assert ranks[1] > ranks[2]


def test_a_reader_with_favourites_stays_near_them():
    # Two rings of three pages without a link between them.
    ring = np.roll(np.eye(3), 1, axis=1)
    links = np.block([[ring, np.zeros((3, 3))], [np.zeros((3, 3)), ring]])
    ranks = pagerank(links, favourites=[1, 0, 0, 0, 0, 0])
    assert ranks[:3].sum() == pytest.approx(1)
    assert ranks[0] > ranks[1] > ranks[2] > 0


def test_never_following_links_leaves_only_the_favourites():
    np.testing.assert_allclose(pagerank(random_links(3 + 1), follow=0, favourites=[1, 1, 2, 0]), [0.25, 0.25, 0.5, 0])


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        pagerank(np.ones((2, 3)))
    with pytest.raises(ValueError):
        pagerank([[0, -1], [1, 0]])
    with pytest.raises(ValueError):
        pagerank(np.eye(2), follow=1)
    with pytest.raises(ValueError):
        pagerank(np.eye(2), favourites=[0, 0])
