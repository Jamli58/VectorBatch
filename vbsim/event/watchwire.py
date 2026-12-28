"""Message sizes of EdgeWatch at event level (li2022edgewatch; DESIGN.md, Section 10.3).

BLS12-381 in compressed form: public keys in G1 (48 B) and signatures in G2 (96 B), as py_ecc's
G2ProofOfPossession of the py_ecc library (DESIGN.md, Section 10); the VRF of Appendix A.3 outputs f_sk(x) in G_T
(576 B) with a proof pi_sk(x) in G1 (48 B). The integrity consensus (Section 3) carries the unsigned
header of CooperEDI (type, TaskID, length and the sender as a 2-byte index: 47 B) and the paper's
fields; the block consensus (Section 4) is signed (that header and a BLS signature). Batched as
DESIGN.md, Section 10.3 says:
  INV        owner -> every server sharing an item: <pk_o, items, reward> (S_d follows from the
             allocation and is not sent, to EdgeWatch's advantage);
  SREQ       validator -> owner: <pk_v, r, c> for every shared item (r and c: 4 B each);
  SRES       owner -> validator: <pk_o, sig_o per shared item>;
  IRM        validator -> every other server: <pk_v, its signature on each item it holds (sig_o
             where it owns the item, sig_v where it validates it), a bitmap over the servers of the
             owners it validated, a result bit per (owner, item)>;
  TICKET     candidate -> every other server: <pk, f_sk(x), pi_sk(x)>;
  BLOCK      leader -> every other server: the VRF value and proof, every server's reputation (8 B)
             and, per concluded investigation, a bitmap over S_d of the rewarded validators;
  CONFIRM, READY       server -> leader: the hash of the block (32 B);
  PRECOMMIT, COMMIT    leader -> every other server: the hash of the block and ceil(2n/3)
             confirmations or ready messages, each a sender index and a signature.
"""
from __future__ import annotations

from vbsim.encoding import HEADER_FIELDS, INDEX_BYTES
from vbsim.event.edgeflow import set_bytes

INV, SREQ, SRES, IRM = "INV", "SREQ", "SRES", "IRM"
TICKET, BLOCK, CONFIRM, PRECOMMIT, READY, COMMIT = "TICKET", "BLOCK", "CONFIRM", "PRECOMMIT", "READY", "COMMIT"
PK_BYTES, SIG_BYTES, VRF_BYTES, VRF_PROOF_BYTES = 48, 96, 576, 48
REWARD_BYTES, SEED_BYTES, COUNT_BYTES, REPUTATION_BYTES, HASH_BYTES = 8, 4, 4, 8, 32
UNSIGNED = sum(size for _, size in HEADER_FIELDS) + INDEX_BYTES
SIGNED = UNSIGNED + SIG_BYTES


def _bits(count: int) -> int:
    return -(-count // 8)


def _check(name: str, value: int, low: int = 0) -> None:
    if value < low:
        raise ValueError(f"{name} must be at least {low}, got {value}")


def invitation_size(held: int, m: int) -> int:
    return UNSIGNED + PK_BYTES + REWARD_BYTES + set_bytes(held, m)


def sampling_request_size() -> int:
    return UNSIGNED + PK_BYTES + SEED_BYTES + COUNT_BYTES


def sampling_response_size(shared: int) -> int:
    _check("the shared items", shared, 1)
    return UNSIGNED + PK_BYTES + SIG_BYTES * shared


def result_size(n: int, held: int, entries: int) -> int:
    """An IRM of a validator that holds `held` items and reports `entries` (owner, item) results."""
    _check("n", n, 1)
    _check("the held items", held)
    _check("the entries", entries)
    return UNSIGNED + PK_BYTES + SIG_BYTES * held + _bits(n) + _bits(entries)


def ticket_size() -> int:
    return UNSIGNED + PK_BYTES + VRF_BYTES + VRF_PROOF_BYTES


def block_size(n: int, rewarded: int) -> int:
    """A block for n servers whose rewarded-validator bitmaps take `rewarded` bytes."""
    _check("n", n, 1)
    _check("the rewarded bytes", rewarded)
    return SIGNED + VRF_BYTES + VRF_PROOF_BYTES + REPUTATION_BYTES * n + rewarded


def vote_size() -> int:
    return SIGNED + HASH_BYTES


def certificate_size(votes: int) -> int:
    _check("the votes", votes, 1)
    return SIGNED + HASH_BYTES + votes * (INDEX_BYTES + SIG_BYTES)
