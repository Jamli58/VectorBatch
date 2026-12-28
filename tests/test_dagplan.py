import unittest

from vbsim.event.dagcore import Dag, add, make_vertex
from vbsim.event.dagplan import SELECT, Plan, edges, selected

Q = 3
ROUND_1 = tuple(make_vertex(1, s, block=f"v{s}") for s in range(4))


def dag_of(*vertices, n=4):
    dag = Dag(n)
    for v in vertices:
        dag = add(dag, v)
    return dag


class SelectTest(unittest.TestCase):
    def test_the_coalition_comes_first_even_after_harmless_honest_vertices(self):
        plan = Plan(fault=SELECT, coalition=frozenset({3}), favour=lambda block: 0)
        self.assertEqual(selected(dag_of(*ROUND_1), 2, plan, Q), 0b1011)

    def test_the_least_harmful_vertices_follow_and_nothing_else_is_referred_to(self):
        rounds = ROUND_1 + tuple(make_vertex(2, s, 0b0111) for s in range(3)) + (make_vertex(2, 3, 0b1111),)
        plan = Plan(fault=SELECT, coalition=frozenset({0}), favour=lambda block: int(block == "v3"))
        strong, weak = edges(dag_of(*rounds), 3, plan, Q)
        self.assertEqual(strong, 0b0111)                             # (2, 3) carries v3 in its history
        self.assertEqual(weak, (0,))                                 # and no weak edge brings (1, 3) back


if __name__ == "__main__":
    unittest.main()
