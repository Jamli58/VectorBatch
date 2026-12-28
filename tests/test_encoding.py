import unittest

from vbsim.allocation import Allocation
from vbsim.encoding import (ED25519_INDEX, ED25519_PK, ENCODINGS, RSA2048_INDEX, RSA2048_PK, SUITES, Traffic,
                            VoterLoad, commit_vote_bytes, data_vote_bytes, header_bytes, index_bits,
                            task_traffic, validator_traffic, vote_loads)
from vbsim.replicas import ReplicaStates
from vbsim.tally import Verdict


class HeaderTest(unittest.TestCase):
    def test_suites(self):
        # type 1 + did 32 + epoch 4 + task 4 + length 4 = 45, then sender and signature
        self.assertEqual(header_bytes(RSA2048_PK), 45 + 270 + 256)
        self.assertEqual(header_bytes(RSA2048_INDEX), 45 + 2 + 256)
        self.assertEqual(header_bytes(ED25519_PK), 45 + 32 + 64)
        self.assertEqual(header_bytes(ED25519_INDEX), 45 + 2 + 64)
        self.assertEqual(set(SUITES), {"rsa2048-pk", "rsa2048-index", "ed25519-pk", "ed25519-index"})


class SizeTest(unittest.TestCase):
    def test_index_bits(self):
        self.assertEqual([index_bits(s) for s in (1, 2, 3, 4, 5, 256, 257, 267, 400)],
                         [1, 1, 2, 2, 3, 8, 9, 9, 9])
        with self.assertRaises(ValueError):
            index_bits(0)

    def test_data_votes_at_the_default_setting(self):
        # |S_i| ~ 267 for M = 400, r = 40, n = 60
        self.assertEqual(data_vote_bytes("ternary", 400, 267, 0), 100)
        self.assertEqual(data_vote_bytes("positional", 400, 267, 0), 34)
        self.assertEqual(data_vote_bytes("adaptive", 400, 267, 0), 1 + 4)
        self.assertEqual(data_vote_bytes("adaptive", 400, 267, 3), 1 + 4 + 4)   # 3 x 9 bits
        self.assertEqual(data_vote_bytes("adaptive", 400, 267, 267), 1 + 34)
        self.assertEqual(data_vote_bytes("positional", 400, 0, 0), 0)

    def test_commit_votes_at_the_default_setting(self):
        self.assertEqual(commit_vote_bytes("ternary", 400, 10), 100)
        self.assertEqual(commit_vote_bytes("positional", 400, 10), 100)
        self.assertEqual(commit_vote_bytes("adaptive", 400, 0), 1 + 4)
        self.assertEqual(commit_vote_bytes("adaptive", 400, 10), 1 + 4 + 13)   # 10 x (9 + 1) bits
        self.assertEqual(commit_vote_bytes("adaptive", 400, 400), 1 + 80)      # 5 entries per byte
        self.assertEqual(commit_vote_bytes("adaptive", 401, 401), 1 + 81)

    def test_adaptive_never_costs_more_than_one_flag_byte_over_the_dense_forms(self):
        for m in (1, 7, 400, 1000):
            for k in range(0, m + 1, max(1, m // 13)):
                self.assertLessEqual(commit_vote_bytes("adaptive", m, k), 1 + -(-m // 5))
                self.assertLessEqual(data_vote_bytes("adaptive", m, m, k), 1 + -(-m // 8))

    def test_invalid_sizes(self):
        for call in (lambda: data_vote_bytes("dense", 400, 10, 0), lambda: data_vote_bytes("adaptive", 400, 401, 0),
                     lambda: data_vote_bytes("adaptive", 400, 10, 11), lambda: data_vote_bytes("adaptive", 0, 0, 0),
                     lambda: commit_vote_bytes("adaptive", 400, 401), lambda: commit_vote_bytes("adaptive", 400, -1),
                     lambda: commit_vote_bytes("packed", 400, 0)):
            with self.assertRaises(ValueError):
                call()
        self.assertEqual(ENCODINGS, ("ternary", "positional", "adaptive"))


class TrafficTest(unittest.TestCase):
    def test_one_validator_at_the_default_setting(self):
        load = VoterLoad(held=267, zeros=0, exceptions=0)
        traffic = validator_traffic(60, 400, load, RSA2048_PK, "positional")
        self.assertEqual(traffic, Traffic(messages=3 * 59, init=59 * 571, data=59 * (571 + 34),
                                          commit=59 * (571 + 100), content=59 * (34 + 100)))
        self.assertEqual(traffic.total, 108_973)
        without_init = validator_traffic(60, 400, load, RSA2048_PK, "positional", with_init=False)
        self.assertEqual((without_init.messages, without_init.total), (2 * 59, 108_973 - 59 * 571))
        small = validator_traffic(60, 400, load, ED25519_INDEX, "adaptive")
        self.assertEqual(small.total, 59 * 111 + 2 * 59 * (111 + 5))

    def test_task_sums_validators(self):
        loads = (VoterLoad(267, 0, 0),) * 60
        one = validator_traffic(60, 400, loads[0], RSA2048_PK, "positional")
        total = task_traffic(60, 400, loads, RSA2048_PK, "positional")
        self.assertEqual(total.total, 60 * one.total)
        self.assertEqual(total.messages, 3 * 60 * 59)
        with self.assertRaises(ValueError):
            task_traffic(60, 400, loads[:59], RSA2048_PK, "positional")

    def test_invalid_loads(self):
        with self.assertRaises(ValueError):
            VoterLoad(held=3, zeros=4, exceptions=0)
        with self.assertRaises(ValueError):
            VoterLoad(held=3, zeros=0, exceptions=-1)
        with self.assertRaises(ValueError):
            validator_traffic(1, 400, VoterLoad(1, 0, 0), RSA2048_PK, "positional")

    def test_loads_from_allocation_states_and_verdicts(self):
        alloc = Allocation(4, (0b0011, 0b0110, 0b1100))
        states = ReplicaStates(bad=(0b0010, 0, 0b1000))
        gamma = (Verdict.CORRECT, Verdict.CORRUPTED, Verdict.INCONCLUSIVE)
        self.assertEqual(vote_loads(alloc, states, gamma),
                         (VoterLoad(1, 0, 2), VoterLoad(2, 1, 2), VoterLoad(2, 0, 2), VoterLoad(1, 1, 2)))
        with self.assertRaises(ValueError):
            vote_loads(alloc, states, gamma[:2])


if __name__ == "__main__":
    unittest.main()
