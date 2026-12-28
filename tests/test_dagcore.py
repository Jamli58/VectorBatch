import unittest

from vbsim.event.dagcore import (Dag, Order, add, agreed_votes, data_votes, has_parents, history, leader, make_vertex,
                                 strong_path, try_commit, votes, weak_edges)

N, F = 4, 1
ALL = 0b1111


def build(rows, n=N):
    """rows: per round, {source: (strong mask, block)}; weak edges as Algorithm 1 sets them."""
    dag = Dag(n)
    for r, row in enumerate(rows, start=1):
        for source, (strong, block) in sorted(row.items()):
            weak = weak_edges(dag, r, strong) if r > 2 else None
            dag = add(dag, make_vertex(r, source, strong, weak, block))
    return dag


def bypassed(n=N):
    """Six full rounds, except that round 4 refers to every round-3 vertex but the leader's, (3, 0),
    which round 5 reaches by weak edges only."""
    first = {s: (0, f"v{s}") for s in range(n)}
    every, but_0 = {s: ((1 << n) - 1, None) for s in range(n)}, {s: ((1 << n) - 2, None) for s in range(n)}
    return build([first, every, every, but_0, every, every], n)


def full(rounds, n=N):
    """Every vertex of every round, each with strong edges to all of the previous round."""
    first = {s: (0, f"v{s}") for s in range(n)}
    later = {s: ((1 << n) - 1, None) for s in range(n)}
    return build([first] + [later] * (rounds - 1), n)


class LeaderTest(unittest.TestCase):
    def test_odd_rounds_rotate_so_that_validator_0_leads_round_3(self):
        self.assertEqual([leader(r, N) for r in (1, 3, 5, 7, 9, 11)], [3, 0, 1, 2, 3, 0])

    def test_even_rounds_have_no_leader(self):
        self.assertEqual([leader(r, N) for r in (0, 2, 4)], [None, None, None])


class VertexTest(unittest.TestCase):
    def test_round_1_refers_to_the_genesis_only(self):
        with self.assertRaises(ValueError):
            make_vertex(1, 0, strong=0b1)
        with self.assertRaises(ValueError):
            make_vertex(2, 0, strong=0b11, weak=(0b1,))   # weak edges reach rounds up to r - 2

    def test_the_digest_depends_on_the_content(self):
        a, b = make_vertex(2, 0, 0b0111), make_vertex(2, 0, 0b1110)
        self.assertNotEqual(a.digest, b.digest)
        self.assertEqual(a.digest, make_vertex(2, 0, 0b0111).digest)
        self.assertEqual(make_vertex(3, 1, 0b111).weak, (0,))
        self.assertNotEqual(make_vertex(2, 0, 0b0111, salt=1).digest, a.digest)   # an equivocator's second version

    def test_edges_count_strong_and_weak(self):
        self.assertEqual(make_vertex(4, 0, 0b0111, (0b1000, 0b0001)).edges, 5)


class DagTest(unittest.TestCase):
    def test_a_vertex_enters_only_after_every_vertex_it_refers_to(self):
        dag = build([{0: (0, "a"), 1: (0, "b"), 2: (0, "c")}])
        late = make_vertex(2, 0, 0b1011)
        self.assertFalse(has_parents(dag, late))
        with self.assertRaises(ValueError):
            add(dag, late)
        self.assertTrue(has_parents(dag, make_vertex(2, 0, 0b0111)))

    def test_one_vertex_per_source_and_round(self):
        dag = build([{0: (0, "a")}])
        with self.assertRaises(ValueError):
            add(dag, make_vertex(1, 0, block="b"))

    def test_strong_path_follows_strong_edges_only(self):
        dag = build([{s: (0, s) for s in range(4)},
                     {0: (0b0111, None), 1: (0b0111, None), 2: (0b0111, None)},
                     {0: (0b0111, None)}])
        top = dag.get(3, 0)
        self.assertEqual(top.weak, (0b1000,))                       # vertex (1, 3) has no other path
        self.assertTrue(strong_path(dag, top, dag.get(1, 2)))
        self.assertFalse(strong_path(dag, top, dag.get(1, 3)))      # only a weak edge leads there
        self.assertEqual([(v.round, v.source) for v in history(dag, top)],
                         [(1, 0), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1), (2, 2), (3, 0)])

    def test_weak_edges_skip_what_strong_edges_reach(self):
        dag = full(2)
        self.assertEqual(weak_edges(dag, 3, ALL), (0,))
        self.assertEqual(weak_edges(dag, 3, 0b0001), (0,))          # (2, 0) reaches all of round 1

    def test_paths_follow_the_weak_edges_of_the_vertices_they_reach(self):
        dag = bypassed()
        self.assertEqual(dag.get(5, 1).weak, (0, 0, 0b0001))         # (3, 0) by a weak edge only
        self.assertEqual(dag.get(6, 0).weak, (0, 0, 0, 0))           # reached through round 5: no weak edge
        self.assertIn(dag.get(3, 0), history(dag, make_vertex(6, 0, 0b0010)))


class CommitTest(unittest.TestCase):
    def test_f_plus_1_votes_commit_the_leader_and_deliver_its_history(self):
        dag = build([{s: (0, f"v{s}") for s in range(4)},
                     {0: (0b1111, None)}])                          # one vote for (1, 3)
        self.assertEqual(votes(dag, 1), 1)
        self.assertEqual(try_commit(dag, Order(), 1, F), Order())
        dag = add(dag, make_vertex(2, 1, 0b1110))
        order = try_commit(dag, Order(), 1, F)
        self.assertEqual(order.committed, 1)
        self.assertEqual([(v.round, v.source) for v in order.sequence], [(1, 3)])
        self.assertEqual(data_votes(order), ((3, "v3"),))

    def test_a_later_leader_orders_a_reachable_earlier_one_first(self):
        dag = full(6)
        order = try_commit(dag, Order(), 5, F)
        self.assertEqual(order.committed, 5)
        leaders = [v for v in order.sequence if leader(v.round, N) == v.source and v.round % 2]
        self.assertEqual([(v.round, v.source) for v in leaders], [(1, 3), (3, 0), (5, 1)])
        self.assertEqual(order.sequence[0], dag.get(1, 3))           # the round-1 leader's history comes first
        self.assertEqual(len(data_votes(order)), 4)
        self.assertEqual(try_commit(dag, order, 3, F), order)        # nothing again once ordered
        self.assertEqual(try_commit(dag, order, 5, F), order)        # nor the same leader twice

    def test_the_agreed_set_stops_at_the_first_leader_that_brings_enough_data_votes(self):
        order = try_commit(full(6), Order(), 5, F)
        self.assertEqual(order.cuts, (1, 9, 17))                     # (1, 3); then rounds 1-3; then rounds 3-5
        self.assertIsNone(agreed_votes(order, 5))
        self.assertEqual(agreed_votes(order, 2), ((0, "v0"), (1, "v1"), (2, "v2"), (3, "v3")))
        self.assertEqual(agreed_votes(order, 1), ((3, "v3"),))
        self.assertIsNone(agreed_votes(Order(), 1))

    def test_a_leader_without_a_strong_path_is_delivered_but_not_ordered(self):
        dag = bypassed()
        order = try_commit(dag, Order(), 5, F)
        self.assertEqual(order.cuts, (1, 17))                        # (1, 3), then (5, 1): never (3, 0) alone
        self.assertIn(dag.get(3, 0), order.sequence[1:])             # but in (5, 1)'s causal history

    def test_an_unreachable_leader_is_skipped(self):
        first = {s: (0, f"v{s}") for s in range(4)}
        rows = [first, {s: (0b1111, None) for s in range(4)},
                {s: (0b1111, None) for s in range(1, 4)},             # the round-3 leader (0) is missing
                {s: (0b1110, None) for s in range(4)},
                {s: (0b1111, None) for s in range(4)},
                {s: (0b1111, None) for s in range(4)}]
        dag = build(rows)
        order = try_commit(dag, Order(), 5, F)
        rounds = sorted({v.round for v in order.sequence if leader(v.round, N) == v.source and v.round % 2})
        self.assertEqual(rounds, [1, 5])
        self.assertEqual(sorted(s for s, _ in data_votes(order)), [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
