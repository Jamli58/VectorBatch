import random
import unittest

from vbsim.codec import (decode_commit_vote, decode_data_vote, encode_commit_vote, encode_data_vote, pack_bits,
                         pack_fields, pack_trits, unpack_bits, unpack_fields, unpack_trits)
from vbsim.encoding import ENCODINGS, commit_vote_bytes, data_vote_bytes
from vbsim.tally import Verdict

C, X, I = Verdict.CORRECT, Verdict.CORRUPTED, Verdict.INCONCLUSIVE


class PackingTest(unittest.TestCase):
    def test_bits(self):
        self.assertEqual(pack_bits((1, 0, 1, 1, 0, 0, 0, 0, 1)), b"\x0d\x01")
        self.assertEqual(unpack_bits(b"\x0d\x01", 9), (1, 0, 1, 1, 0, 0, 0, 0, 1))
        self.assertEqual(pack_bits(()), b"")

    def test_fields(self):
        self.assertEqual(pack_fields((5, 3), 3), b"\x1d")
        self.assertEqual(unpack_fields(b"\x1d", 2, 3), (5, 3))
        with self.assertRaises(ValueError):
            pack_fields((8,), 3)

    def test_trits(self):
        self.assertEqual(pack_trits((2, 1, 0, 0, 0)), b"\x05")
        self.assertEqual(pack_trits((2,) * 5), bytes([242]))
        self.assertEqual(len(pack_trits((1,) * 6)), 2)
        self.assertEqual(unpack_trits(pack_trits((2, 0, 1, 1, 2, 0, 2)), 7), (2, 0, 1, 1, 2, 0, 2))
        with self.assertRaises(ValueError):
            pack_trits((3,))
        with self.assertRaises(ValueError):
            unpack_trits(bytes([243]), 5)

    def test_short_input_is_rejected(self):
        with self.assertRaises(ValueError):
            unpack_bits(b"\x01", 9)
        with self.assertRaises(ValueError):
            unpack_fields(b"\x01", 3, 3)


class DataVoteTest(unittest.TestCase):
    held = (0, 2, 5)
    votes = (1, 0, 1)

    def test_encodings_of_a_small_vote(self):
        self.assertEqual(len(encode_data_vote("ternary", 8, self.held, self.votes)), 2)
        self.assertEqual(encode_data_vote("positional", 8, self.held, self.votes), b"\x05")
        self.assertEqual(encode_data_vote("adaptive", 8, self.held, self.votes), b"\x00\x05")
        for encoding in ENCODINGS:
            data = encode_data_vote(encoding, 8, self.held, self.votes)
            self.assertEqual(decode_data_vote(encoding, 8, self.held, data), self.votes)

    def test_sizes_match_the_size_model(self):
        rng = random.Random(11)
        for _ in range(200):
            m = rng.randint(1, 600)
            held = tuple(sorted(rng.sample(range(m), rng.randint(0, m))))
            zeros = rng.randint(0, len(held))
            votes = tuple(rng.sample([0] * zeros + [1] * (len(held) - zeros), len(held)))
            for encoding in ENCODINGS:
                data = encode_data_vote(encoding, m, held, votes)
                self.assertEqual(len(data), data_vote_bytes(encoding, m, len(held), zeros))
                self.assertEqual(decode_data_vote(encoding, m, held, data), votes)

    def test_malformed_votes(self):
        with self.assertRaises(ValueError):
            encode_data_vote("positional", 8, self.held, (1, 0))
        with self.assertRaises(ValueError):
            encode_data_vote("positional", 8, (0, 8), (1, 1))
        with self.assertRaises(ValueError):
            encode_data_vote("positional", 8, (2, 0), (1, 1))
        with self.assertRaises(ValueError):
            decode_data_vote("adaptive", 8, self.held, b"\x07\x05")
        with self.assertRaises(ValueError):
            decode_data_vote("positional", 8, self.held, b"\x05\x00")
        ternary = bytearray(encode_data_vote("ternary", 8, self.held, self.votes))
        ternary[0] ^= 0b1100   # item 1 is not held, so its entry must be bot
        with self.assertRaises(ValueError):
            decode_data_vote("ternary", 8, self.held, bytes(ternary))


class CommitVoteTest(unittest.TestCase):
    def test_default_setting(self):
        gamma = (X,) * 4 + (I,) * 6 + (C,) * 390
        self.assertEqual(len(encode_commit_vote("adaptive", gamma)), 18)
        self.assertEqual(len(encode_commit_vote("positional", gamma)), 100)
        self.assertEqual(len(encode_commit_vote("adaptive", (X,) * 400)), 81)
        for encoding in ENCODINGS:
            self.assertEqual(decode_commit_vote(encoding, 400, encode_commit_vote(encoding, gamma)), gamma)

    def test_sizes_match_the_size_model(self):
        rng = random.Random(12)
        for _ in range(200):
            m = rng.randint(1, 600)
            k = rng.randint(0, m)
            gamma = tuple(rng.sample([C] * (m - k) + [rng.choice((X, I)) for _ in range(k)], m))
            for encoding in ENCODINGS:
                data = encode_commit_vote(encoding, gamma)
                self.assertEqual(len(data), commit_vote_bytes(encoding, m, k))
                self.assertEqual(decode_commit_vote(encoding, m, data), gamma)

    def test_malformed_commit_votes(self):
        with self.assertRaises(ValueError):
            encode_commit_vote("adaptive", ())
        with self.assertRaises(ValueError):
            decode_commit_vote("adaptive", 400, b"\x02" + bytes(80))
        with self.assertRaises(ValueError):
            decode_commit_vote("positional", 400, bytes(99))
        exceptions = encode_commit_vote("adaptive", (C,) * 350 + (X,) + (C,) * 49)
        self.assertEqual(len(exceptions), 1 + 4 + 2)
        with self.assertRaises(ValueError):
            decode_commit_vote("adaptive", 300, exceptions)   # same index width, but item 350 does not exist
        wrong_count = exceptions[:1] + (2).to_bytes(4, "little") + exceptions[5:]
        with self.assertRaises(ValueError):
            decode_commit_vote("adaptive", 400, wrong_count)


if __name__ == "__main__":
    unittest.main()
