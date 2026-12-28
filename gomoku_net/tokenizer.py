"""Generic character + position tokenizer for LoopedWSP runner.

Maps each character of any text string to two integer fields:
  field 0: ASCII byte code clipped to 0..127
  field 1: character index clipped to 0..255

Works unchanged on any non-empty text; knows nothing about Gomoku, grids, stones, or coordinates.
"""


def tokenize(text: str):
    return [(min(max(ord(ch), 0), 127), min(i, 255)) for i, ch in enumerate(text)]
