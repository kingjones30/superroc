"""Writes image_positions.inc: picture positions from the model's own code.

  python3 make_image_positions.py modeling_bailing_moe_v3_vl.py > image_positions.inc

The two functions that decide the positions, `get_rope_index` (three positions
for every token) and `apply_video_rope` (which of the three turns which rotary
pair), are cut out of the file the model is published with and run as they
stand, on made-up token ids. Needs torch, no weights.
"""

import ast
import sys
import types
from typing import Optional

import torch

PAD, START, END = 7, 8, 9


def cut(tree, name):
    """The source function `name`, compiled alone."""
    found = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(found) == 1, name
    scope = {"torch": torch, "Optional": Optional}
    exec(compile(ast.Module(found, []), name, "exec"), scope)
    return scope[name]


tree = ast.parse(open(sys.argv[1], encoding="utf8").read())
index = cut(tree, "get_rope_index")
axes = cut(tree, "apply_video_rope")

model = types.SimpleNamespace(_vl_config=types.SimpleNamespace(
    vision_config=types.SimpleNamespace(spatial_merge_size=2),
    text_config=types.SimpleNamespace(),
    image_token_id=PAD, video_token_id=6, vision_start_token_id=START, video_start_token_id=5))


def case(name, parts):
    """parts: a number = that many text tokens, (columns, rows) = a picture."""
    ids, grids = [], []
    for part in parts:
        if isinstance(part, int):
            ids += [1] * part
        else:
            columns, rows = part
            grids.append((columns, rows))
            ids += [START] + [PAD] * (columns * rows) + [END]
    thw = torch.tensor([[1, 2 * r, 2 * c] for c, r in grids]) if grids else None
    got, delta = index(model, torch.tensor([ids]), image_grid_thw=thw)
    rows = [f"{t},{h},{w}" for t, h, w in got[:, 0].T.tolist()]
    print(f'    {{"{name}",')
    print("     {" + ",".join(map(str, ids)) + "},")
    print("     {" + ",".join(f"{{{c},{r}}}" for c, r in grids) + "},")
    print("     {" + ", ".join(rows) + "},")
    print(f"     {len(ids) + int(delta)}}},")


print("// Written by make_image_positions.py from the published model code; do not edit.")
print("// {name, token ids (7 = picture slot), {columns, rows} per picture,")
print("//  time,height,width per token, position of the next token}")
print("// clang-format off")
print("const Case kCases[] = {")
case("text only", [6])
case("2 by 2", [3, (2, 2), 2])
case("3 columns, 5 rows", [4, (3, 5), 3])
case("5 columns, 3 rows", [4, (5, 3), 3])
case("4 by 4", [2, (4, 4), 1])
case("two pictures, text between", [5, (3, 5), 4, (4, 4), 3])
case("two pictures side by side", [2, (2, 2), (3, 2), 2])
case("wide picture first", [(9, 1), 2])
print("};")
# Every channel carries the number of its axis, so the result names the axis.
label = torch.arange(3).view(3, 1, 1, 1).expand(3, 1, 1, 64)
picked, _ = axes(None, label, label, [8, 12, 12])
pairs = picked.flatten().tolist()
assert pairs[:32] == pairs[32:]
print("// 0 = time, 1 = height, 2 = width, for the 32 rotary pairs of [8, 12, 12].")
print("const int kPairAxis[32] = {" + ",".join(map(str, pairs[:32])) + "};")
print("// clang-format on")
