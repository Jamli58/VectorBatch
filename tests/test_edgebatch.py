import random
import unittest

from tests import edgebatch_reference as ref
from vbsim.allocation import Allocation, server_items
from vbsim.bits import bits_of, mask_of
from vbsim.edgebatch.csa import View, assign, objective, select
from vbsim.edgebatch.params import EdgeParams
from vbsim.edgebatch.reputation import (adjust, initial_levels, levels_from_values, lookup_sum, value_of,
                                        values_of)
from vbsim.edgebatch.score import replica_confusion, server_confusion
from vbsim.edgebatch.setup import edgebatch_allocation, fixed_fraction_states
from vbsim.edgebatch.task import (Adversary, EdgeState, initial_state, make_proofs, responses, run_round, run_task,
                                  settle, view_of)
from vbsim.metrics import Confusion
from vbsim.replicas import ReplicaStates
from vbsim.roles import oblivious

# Six servers. Server 0 holds items 0-3; 1 holds {0,1,4}; 2 holds {2,3,5}; 3 holds {0,1,2,3};
# 4 holds {0,2}; 5 holds {1,3}. Items 4 and 5 have one holder each.
SIX = Allocation(6, (0b011011, 0b101011, 0b011101, 0b101101, 0b000010, 0b000100))
HONEST = Adversary()
PARAMS = EdgeParams()


def bad(n_items: int, replicas: dict[int, int]) -> ReplicaStates:
    """replicas maps item -> mask of servers whose replica is corrupted."""
    return ReplicaStates(tuple(replicas.get(j, 0) for j in range(n_items)))


def task_on_six(states: ReplicaStates, adversary: Adversary, seed: int = 1):
    rng = random.Random(seed)
    holdings = server_items(SIX)
    proofs = make_proofs(rng, SIX, states, PARAMS.rho)
    return run_task(rng, holdings, proofs, initial_state(holdings, PARAMS), 0, adversary, PARAMS)


class ReputationTest(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(initial_levels(0b1011, 1.0), ((1.0, 0b1011),))
        self.assertEqual(initial_levels(0, 1.0), ())
        self.assertEqual(adjust(((1.0, 0b1111),), 0b0011, 1.0, 0.0, 10.0, 1.0), ((1.0, 0b1100), (2.0, 0b0011)))
        self.assertEqual(adjust(((9.5, 0b1),), 0b1, 1.0, 0.0, 10.0, 1.0), ((10.0, 0b1),))
        self.assertEqual(adjust(((1.0, 0b01),), 0b10, -0.5, 0.0, 10.0, 1.0), ((0.5, 0b10), (1.0, 0b01)))
        self.assertEqual(adjust(((1.0, 0b01), (2.0, 0b10)), 0b01, 1.0, 0.0, 10.0, 1.0), ((2.0, 0b11),))

    def test_lookups(self):
        levels = ((1.0, 0b0011), (2.5, 0b0100))
        self.assertEqual(lookup_sum(levels, 0b1111, 1.0), 5.5)
        self.assertEqual(value_of(levels, 2, 1.0), 2.5)
        self.assertEqual(value_of(levels, 3, 0.0), 0.0)
        self.assertEqual(values_of(levels), {0: 1.0, 1: 1.0, 2: 2.5})
        self.assertEqual(levels_from_values({0: 1.0, 1: 1.0, 2: 2.5}.items()), levels)


class SelectionOnSixServersTest(unittest.TestCase):
    def test_combinations_objectives_and_assignments(self):
        holdings = server_items(SIX)
        view = view_of(initial_state(holdings, PARAMS))
        pool = responses(holdings, holdings[0], 0, HONEST)
        self.assertEqual([c.server for c in pool], [1, 2, 3, 4, 5])
        combos = select(pool, holdings[0], view, PARAMS)
        self.assertEqual([tuple(c.server for c in combo) for combo in combos], [(3,), (1, 2), (4, 5)])
        scores = [objective(combo, holdings[0], view, PARAMS.beta) for combo in combos]
        for got, expected in zip(scores, (0.75, 0.65, 0.65)):
            self.assertAlmostEqual(got, expected)
        self.assertEqual(assign(combos[1], holdings[0], view), (0b0011, 0b1100))
        self.assertEqual(assign(combos[2], holdings[0], view), (0b0101, 0b1010))


def random_reputation(rng: random.Random, holdings: tuple[int, ...], m: int) -> tuple[dict[int, float], ...]:
    reps = []
    for held in holdings:
        values = {j: rng.randrange(21) / 2 for j in bits_of(held)}
        values.update({j: rng.randrange(21) / 2 for j in range(m) if rng.random() < 0.05})
        reps.append(values)
    return tuple(reps)


class MatchesTheOriginalTest(unittest.TestCase):
    def test_selection_assignment_and_settlement(self):
        rng = random.Random(2026)
        for trial in range(150):
            n, m = rng.randint(6, 14), rng.randint(8, 40)
            holdings = server_items(edgebatch_allocation(rng, n, m))
            reps = random_reputation(rng, holdings, m)
            timeliness = tuple(rng.choice((0.0, 1.0, 0.5, 1 / 3)) for _ in range(n))
            view = View(tuple(levels_from_values(r.items()) for r in reps), timeliness, n)
            initiator = rng.randrange(n)
            target = holdings[initiator]
            params = EdgeParams(k=rng.randint(1, 5), beta=rng.choice((0.5, 0.3, 0.8)))
            # some Byzantine servers claim the whole target, which exercises the default reputations
            overclaiming = mask_of(s for s in range(n) if rng.random() < 0.15)
            adversary = Adversary(overclaiming, "disrupt", overclaim=True) if overclaiming else HONEST
            combos = select(responses(holdings, target, initiator, adversary), target, view, params)

            target_list = list(bits_of(target))
            replies = [(s, set(target_list) if overclaiming >> s & 1 else set(bits_of(holdings[s] & target)))
                       for s in range(n) if s != initiator]
            rep_dicts = dict(enumerate(reps))
            expected = ref.csa_main(replies, target_list, rep_dicts, dict(enumerate(timeliness)), n, params.beta,
                                    params.k)
            self.assertEqual([tuple(c.server for c in combo) for combo in combos],
                             [tuple(s for s, _ in combo) for combo in expected], f"trial {trial}")
            assignments = tuple(assign(combo, target, view) for combo in combos)
            for combo, mine, theirs in zip(combos, assignments, expected):
                self.assertEqual(objective(combo, target, view, params.beta),
                                 ref.calculate_objective_score(theirs, target_list, rep_dicts,
                                                               dict(enumerate(timeliness)), n, params.beta))
                wanted = ref.assign_data_items(theirs, target_list, rep_dicts)
                self.assertEqual(mine, tuple(mask_of(wanted[s]) for s, _ in theirs))
            if not combos:
                continue
            matched = rng.choice([None] + list(range(len(combos))))
            last = tuple(rng.choice((None, 0, 1)) for _ in range(n))
            state = EdgeState(view.reputation, last, 7)
            after = settle(state, initiator, target, combos, assignments, matched, params)
            want_rep, want_last = ref.apply_settlement(rep_dicts, dict(enumerate(last)), 7, initiator, target_list,
                                                       expected, matched is not None, matched or 0)
            self.assertEqual([values_of(levels) for levels in after.reputation], [want_rep[s] for s in range(n)])
            self.assertEqual(after.last_verified, tuple(want_last[s] for s in range(n)))
            self.assertEqual(after.now, 8)


class OptimizationTest(unittest.TestCase):
    def test_a_redundant_member_is_dropped(self):
        # target items 0-5; A = {0,1,2,3} is picked first, then B = {0,1,4} and C = {2,3,5} make it
        # redundant, and dropping it raises h_score from 1/3 to 2/3 at equal reputations
        holdings = (0b111111, 0b001111, 0b010011, 0b101100)
        view = view_of(initial_state(holdings, PARAMS))
        combos = select(responses(holdings, holdings[0], 0, HONEST), holdings[0], view, PARAMS)
        self.assertEqual([tuple(c.server for c in combo) for combo in combos], [(2, 3)])
        replies = [(s, set(bits_of(holdings[s]))) for s in (1, 2, 3)]
        rep = {s: dict.fromkeys(bits_of(holdings[s]), 1.0) for s in range(4)}
        expected = ref.csa_main(replies, list(range(6)), rep, dict.fromkeys(range(4), 0.0), 4, 0.5, 5)
        self.assertEqual([tuple(s for s, _ in combo) for combo in expected], [(2, 3)])


class TaskOnSixServersTest(unittest.TestCase):
    def test_all_intact(self):
        task, state = task_on_six(bad(6, {}), HONEST)
        self.assertEqual((task.verdict, task.matched, task.combinations), ("intact", 0, ((3,), (1, 2), (4, 5))))
        self.assertEqual((task.counts.responses, task.counts.combinations, task.counts.tried,
                          task.counts.verifier_proofs, task.counts.hashed_items), (5, 3, 1, 1, 8))
        self.assertEqual(values_of(state.reputation[0]), {0: 2.0, 1: 2.0, 2: 2.0, 3: 2.0})
        self.assertEqual(values_of(state.reputation[3]), {0: 2.0, 1: 2.0, 2: 2.0, 3: 2.0})
        self.assertEqual((state.last_verified[3], state.now), (0, 1))

    def test_the_task_keeps_the_assignment_of_each_combination(self):
        holdings = server_items(SIX)
        view = view_of(initial_state(holdings, PARAMS))
        combos = select(responses(holdings, holdings[0], 0, HONEST), holdings[0], view, PARAMS)
        task, _ = task_on_six(bad(6, {}), HONEST)
        self.assertEqual(task.assignments, tuple(assign(combo, holdings[0], view) for combo in combos))
        self.assertEqual(task.assignments, ((0b1111,), (0b0011, 0b1100), (0b0101, 0b1010)))

    def test_corrupted_initiator_fails_every_combination(self):
        task, state = task_on_six(bad(6, {1: 0b000001}), HONEST)
        self.assertEqual((task.verdict, task.counts.tried, task.counts.verifier_proofs), ("corrupt", 3, 5))
        self.assertEqual(values_of(state.reputation[0]), {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0})
        self.assertEqual(values_of(state.reputation[3]), {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0})

    def test_corrupted_verifier_is_penalized(self):
        task, state = task_on_six(bad(6, {2: 0b001000}), HONEST)
        self.assertEqual((task.verdict, task.matched), ("intact", 1))
        self.assertEqual(values_of(state.reputation[3]), {0: 0.5, 1: 0.5, 2: 0.5, 3: 0.5})
        self.assertEqual(values_of(state.reputation[1]), {0: 2.0, 1: 2.0, 4: 1.0})
        self.assertEqual(values_of(state.reputation[2]), {2: 2.0, 3: 2.0, 5: 1.0})

    def test_disruption(self):
        task, _ = task_on_six(bad(6, {}), Adversary(mask_of((3,)), "disrupt"))
        self.assertEqual((task.verdict, task.matched), ("intact", 1))
        task, _ = task_on_six(bad(6, {}), Adversary(mask_of((1, 3, 4)), "disrupt"))
        self.assertEqual(task.verdict, "corrupt")   # an intact honest initiator is judged corrupt

    def test_collusion_hides_corruption(self):
        task, state = task_on_six(bad(6, {1: 0b000001}), Adversary(mask_of((3,)), "collude"))
        self.assertEqual((task.verdict, task.matched), ("intact", 0))
        self.assertEqual(values_of(state.reputation[0])[1], 2.0)

    def test_overclaiming_byzantine_server(self):
        holdings = server_items(SIX)
        pool = responses(holdings, holdings[0], 0, Adversary(mask_of((4,)), "disrupt", overclaim=True))
        self.assertEqual(pool[3].coverage, 0b1111)
        task, _ = task_on_six(bad(6, {}), Adversary(mask_of((4,)), "disrupt", overclaim=True))
        self.assertEqual(task.combinations, ((3,), (4,), (1, 2)))

    def test_adversary_validation(self):
        with self.assertRaises(ValueError):
            Adversary(0, "honest", overclaim=True)
        with self.assertRaises(ValueError):
            Adversary(0, "lie")
        with self.assertRaises(ValueError):
            EdgeParams(k=0)


class RoundAndScoreTest(unittest.TestCase):
    def setUp(self):
        rng = random.Random(3)
        holdings = server_items(SIX)
        self.states = bad(6, {1: 0b000001})
        proofs = make_proofs(rng, SIX, self.states, PARAMS.rho)
        self.tasks, self.state = run_round(rng, holdings, proofs, initial_state(holdings, PARAMS), range(6),
                                           HONEST, PARAMS)

    def test_round(self):
        # items 4 and 5 have no other holder, so servers 1 and 2 cannot be verified
        self.assertEqual([t.verdict for t in self.tasks],
                         ["corrupt", "unverified", "unverified", "intact", "intact", "intact"])
        self.assertEqual(self.state.now, 6)

    def test_scores(self):
        self.assertEqual(replica_confusion(SIX, self.states, self.tasks, 0, "all"), Confusion(tp=1, fp=3, fn=0, tn=14))
        self.assertEqual(server_confusion(SIX, self.states, self.tasks, 0, "all"), Confusion(tp=1, fp=0, fn=0, tn=5))
        self.assertEqual(replica_confusion(SIX, self.states, self.tasks, mask_of((4,)), "honest").tn, 12)
        with self.assertRaises(ValueError):
            replica_confusion(SIX, self.states, self.tasks, 0, "some")


class SetupTest(unittest.TestCase):
    def test_placement_holds_40_to_70_percent(self):
        alloc = edgebatch_allocation(random.Random(4), 60, 400)
        sizes = [h.bit_count() for h in server_items(alloc)]
        self.assertTrue(all(160 <= s <= 280 for s in sizes))
        self.assertEqual(alloc, edgebatch_allocation(random.Random(4), 60, 400))
        with self.assertRaises(ValueError):
            edgebatch_allocation(random.Random(4), 60, 400, low=0.8, high=0.7)

    def test_fixed_fraction_of_replicas_on_corrupted_servers(self):
        rng = random.Random(5)
        alloc = edgebatch_allocation(rng, 60, 400)
        roles = oblivious(rng, 60, 9, 12)
        states = fixed_fraction_states(rng, alloc, roles, 0.3, 0.0)
        holdings = server_items(alloc)
        bad_items = [0] * 60
        for j, mask in enumerate(states.bad):
            for s in bits_of(mask):
                bad_items[s] |= 1 << j
        for s in range(60):
            expected = max(1, int(0.3 * holdings[s].bit_count())) if roles.corrupted >> s & 1 else 0
            self.assertEqual(bad_items[s].bit_count(), expected)

    def test_proofs_are_sums_modulo_rho(self):
        rng = random.Random(6)
        states = bad(6, {2: 0b001000})
        proofs = make_proofs(rng, SIX, states, PARAMS.rho)
        self.assertEqual(proofs.proof(1, 0b0011), (proofs.true[0] + proofs.true[1]) % PARAMS.rho)
        self.assertNotEqual(proofs.proof(3, 0b0100), proofs.true[2])
        self.assertTrue(all(0 <= t < PARAMS.rho for t in proofs.true))


if __name__ == "__main__":
    unittest.main()
