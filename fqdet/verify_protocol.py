"""Check that PROTOCOL.md matches the SHA-256 hash recorded in PROTOCOL.sha256 before any experiment.

The hash covers the protocol as written, up to and including the line "(empty at time of writing)" under
"## Deviations log". The dated entries below that line were appended later, as the deviations log intends.

Usage: python verify_protocol.py
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
text = open(os.path.join(HERE, "PROTOCOL.md"), "rb").read().decode("utf-8").replace("\r\n", "\n")
marker = "(empty at time of writing)"
original = text[:text.index(marker) + len(marker)] + "\n"
recorded = open(os.path.join(HERE, "PROTOCOL.sha256"), encoding="utf-8-sig").read().split()[0].lower()
actual = hashlib.sha256(original.encode("utf-8")).hexdigest()
print("recorded:", recorded)
print("computed:", actual)
print("MATCH" if actual == recorded else "MISMATCH")
