"""A stand-in for an external engine: speaks UCI, picks moves by position hash.

Deterministic, so tests of the driver and the generator have known answers.
"""

import sys

from thunderbolt.rules import Position, move_from_text, move_to_text

position = Position()
for line in sys.stdin:
    words = line.split()
    if not words:
        continue
    if words[0] == "uci":
        print("id name Fake 1\nuciok", flush=True)
    elif words[0] == "isready":
        print("readyok", flush=True)
    elif words[0] == "position":
        position = Position()
        for text in words[words.index("moves") + 1 :] if "moves" in words else []:
            position.push(move_from_text(text))
    elif words[0] == "go":
        moves = sorted(position.legal_moves())
        if not moves:
            print("info depth 1 score mate 0\nbestmove (none)", flush=True)
            continue
        key = position.key
        print("info depth 1 score cp 999 upperbound nodes 1")
        if key % 7 == 0:
            print(f"info depth 2 score mate {key % 5 - 2 or 3} nodes 2")
        else:
            print(f"info depth 2 score cp {key % 201 - 100} nodes 2")
        print(f"bestmove {move_to_text(moves[key % len(moves)])}", flush=True)
    elif words[0] == "quit":
        break
