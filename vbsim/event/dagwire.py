"""Messages of design (b) on a DAG and their sizes (DESIGN.md, Section 11.4).

HDR carries a vertex (its source signs it; Narwhal's block), ACK a validator's signature on a
vertex (digest, round, source), CERT q such signatures (Narwhal's certificate of availability),
FETCH asks a signer of a certificate for the certified vertex that the asker does not hold, and
SUPPLY returns that vertex.
Sizes follow consensus.WireSizes: the signed header, `view` bytes for the round, `digest` bytes per
digest or edge, `signer` bytes per validator index.
"""
from __future__ import annotations

from dataclasses import dataclass

from vbsim.event.consensus import WireSizes
from vbsim.event.dagcore import Vertex

HDR, ACK, CERT, FETCH, SUPPLY = "HDR", "ACK", "CERT", "FETCH", "SUPPLY"


@dataclass(frozen=True)
class Ack:
    round: int
    source: int
    digest: int


@dataclass(frozen=True)
class Cert:
    round: int
    source: int
    digest: int
    signers: tuple[int, ...]


@dataclass(frozen=True)
class Fetch:
    round: int
    source: int
    digest: int


def _framed(wire: WireSizes, payload: int) -> int:
    return wire.header + wire.instance + payload


def hdr_bytes(wire: WireSizes, v: Vertex, block: int) -> int:
    """A vertex with `block` bytes of block: the round, one digest per edge, the block."""
    return _framed(wire, wire.view + wire.digest * v.edges + block)


def ack_bytes(wire: WireSizes) -> int:
    """An ACK or a FETCH: the round, the vertex's digest, its source."""
    return _framed(wire, wire.view + wire.digest + wire.signer)


def cert_bytes(wire: WireSizes, signers: int) -> int:
    return ack_bytes(wire) + signers * (wire.signature + wire.signer)


def embedded(kind: str, body: object) -> int:
    """Signatures inside a message besides its own, which the receiver checks: a certificate's. An
    HDR's own signature is its source's on the vertex; a SUPPLY forwards that vertex as signed by its
    source, so it carries no other signature and its sender signs nothing."""
    return len(body.signers) if kind == CERT and isinstance(body, Cert) else 0
