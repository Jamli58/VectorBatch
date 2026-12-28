import random
import unittest

from vbsim.bits import transpose


class TransposeTest(unittest.TestCase):
    def test_small_case(self):
        # items 0..2 over validators 0..3 -> validators over items
        self.assertEqual(transpose((0b0011, 0b0110, 0b1100), 4), (0b001, 0b011, 0b110, 0b100))

    def test_twice_is_identity(self):
        rng = random.Random(5)
        masks = tuple(rng.getrandbits(37) for _ in range(53))
        self.assertEqual(transpose(transpose(masks, 37), 53), masks)

    def test_empty_rows(self):
        self.assertEqual(transpose((), 3), (0, 0, 0))
        self.assertEqual(transpose((0, 0), 2), (0, 0))

    def test_rejects_bits_beyond_the_width(self):
        with self.assertRaises(ValueError):
            transpose((0b1000,), 3)
        with self.assertRaises(ValueError):
            transpose((-1,), 3)
        with self.assertRaises(ValueError):
            transpose((1,), -1)


if __name__ == "__main__":
    unittest.main()
