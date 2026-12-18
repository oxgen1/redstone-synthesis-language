"""Netlist optimization: constant folding, inversion elimination, comparator peepholes, fan-in flattening, CSE, DCE, macro preservation, and topological sort."""

from __future__ import annotations

import heapq
from dataclasses import dataclass

from .elaborate import CONST0, CONST1, Gate, MacroInst, Netlist
from .lexer import RSLError

Node = Gate | MacroInst


@dataclass
class OptStats:
    gates_before: int
    gates_after: int
    dffs: int
    macros: int
    logic_depth: int


def _is_not(nl: Netlist, net: int) -> int | None:
    g = nl.gates.get(net)
    if g is not None and g.op == "NAND" and len(g.inputs) == 1:
        return g.inputs[0]
    return None


def optimize(nl: Netlist, max_fanin: int = 12) -> tuple[list[Node], OptStats]:
    """Optimize a Netlist in place and return its topologically sorted Gate/MacroInst list."""
    gates_before = len(nl.gates)
    use_cmp = nl.use_comparators

    def remap_all(repl: dict[int, int]) -> None:
        if not repl:
            return

        def r(x: int) -> int:
            seen_r: set[int] = set()
            while x in repl:
                if x in seen_r:
                    raise RSLError("Combinational feedback loop detected during optimization")
                seen_r.add(x)
                x = repl[x]
            return x

        for g in nl.gates.values():
            g.inputs = [r(x) for x in g.inputs]
        for d in nl.dffs:
            d.d = r(d.d)
            d.clk = r(d.clk)
        for m in nl.macros:
            for pname, bits in m.inputs.items():
                m.inputs[pname] = [r(x) for x in bits]
        nl.outputs = [(name, [r(x) for x in bits]) for name, bits in nl.outputs]
        for k in list(repl.keys()):
            nl.gates.pop(k, None)

    for _ in range(16):
        changed = False
        repl: dict[int, int] = {}

        # 1. Simplify each gate locally
        for out, g in list(nl.gates.items()):
            op = g.op
            ins = list(g.inputs)

            if op == "ANDN":
                a, b = ins
                if a == CONST0 or b == CONST1 or a == b:
                    repl[out] = CONST0
                    changed = True
                elif b == CONST0:
                    repl[out] = a
                    changed = True
                elif a == CONST1:
                    g.op, g.inputs = "NAND", [b]
                    changed = True
                elif _is_not(nl, b) is not None:
                    nb = _is_not(nl, b)
                    assert nb is not None
                    g.op, g.inputs = "AND", [a, nb]
                    changed = True
                elif _is_not(nl, a) == b:
                    repl[out] = a
                    changed = True
                continue

            if op in ("XOR", "XNOR"):
                a, b = ins
                is_xnor = op == "XNOR"
                if a == CONST0:
                    if is_xnor:
                        g.op, g.inputs = "NAND", [b]
                    else:
                        repl[out] = b
                    changed = True
                    continue
                if b == CONST0:
                    if is_xnor:
                        g.op, g.inputs = "NAND", [a]
                    else:
                        repl[out] = a
                    changed = True
                    continue
                if a == CONST1:
                    if is_xnor:
                        repl[out] = b
                    else:
                        g.op, g.inputs = "NAND", [b]
                    changed = True
                    continue
                if b == CONST1:
                    if is_xnor:
                        repl[out] = a
                    else:
                        g.op, g.inputs = "NAND", [a]
                    changed = True
                    continue
                if a == b:
                    repl[out] = CONST1 if is_xnor else CONST0
                    changed = True
                    continue
                if _is_not(nl, a) == b or _is_not(nl, b) == a:
                    repl[out] = CONST0 if is_xnor else CONST1
                    changed = True
                    continue
                canon = [a, b] if a <= b else [b, a]
                if canon != g.inputs:
                    g.inputs = canon
                    changed = True
                continue

            if op == "MUX":
                sel, a, b = ins
                if sel == CONST1 or a == b:
                    repl[out] = a
                    changed = True
                    continue
                if sel == CONST0:
                    repl[out] = b
                    changed = True
                    continue
                if a == CONST1 and b == CONST0:
                    repl[out] = sel
                    changed = True
                    continue
                if a == CONST0 and b == CONST1:
                    g.op, g.inputs = "NAND", [sel]
                    changed = True
                    continue
                if a == CONST0:
                    g.op, g.inputs = "ANDN", [b, sel]
                    changed = True
                    continue
                if b == CONST0 or sel == b:
                    g.op, g.inputs = "AND", [sel, a]
                    changed = True
                    continue
                if sel == a or a == CONST1:
                    g.op, g.inputs = "NAND", [nl.not_(sel), nl.not_(b)]
                    changed = True
                    continue
                if b == CONST1:
                    g.op, g.inputs = "NAND", [sel, nl.not_(a)]
                    changed = True
                    continue
                nsel = _is_not(nl, sel)
                if nsel is not None:
                    g.inputs = [nsel, b, a]
                    changed = True
                    continue
                if _is_not(nl, a) == b:
                    g.op, g.inputs = "XOR", [sel, b]
                    changed = True
                    continue
                if _is_not(nl, b) == a:
                    g.op, g.inputs = "XNOR", [sel, a]
                    changed = True
                    continue
                continue

            # ---- NAND / AND ----
            flat: list[int] = []
            for x in ins:
                xg = nl.gates.get(x)
                if xg is not None and xg.op == "AND" and len(flat) + len(xg.inputs) <= max_fanin:
                    flat.extend(xg.inputs)
                    changed = True
                else:
                    flat.append(x)
            ins = list(dict.fromkeys(flat))

            if CONST0 in ins:
                repl[out] = CONST1 if op == "NAND" else CONST0
                changed = True
                continue
            ins = [x for x in ins if x != CONST1]
            if not ins:
                repl[out] = CONST0 if op == "NAND" else CONST1
                changed = True
                continue

            ins_set = set(ins)
            if any(_is_not(nl, x) in ins_set for x in ins):
                repl[out] = CONST1 if op == "NAND" else CONST0
                changed = True
                continue

            if op == "AND" and len(ins) == 1:
                repl[out] = ins[0]
                changed = True
                continue

            if use_cmp and op == "AND" and len(ins) == 2:
                n0 = _is_not(nl, ins[0])
                n1 = _is_not(nl, ins[1])
                if n1 is not None and n0 is None:
                    g.op, g.inputs = "ANDN", [ins[0], n1]
                    changed = True
                    continue
                if n0 is not None and n1 is None:
                    g.op, g.inputs = "ANDN", [ins[1], n0]
                    changed = True
                    continue

            if op == "NAND" and len(ins) == 1:
                child = nl.gates.get(ins[0])
                if child is not None:
                    if child.op == "NAND":
                        if len(child.inputs) == 1:
                            repl[out] = child.inputs[0]
                        else:
                            g.op, g.inputs = "AND", list(child.inputs)
                        changed = True
                        continue
                    if child.op == "XOR":
                        g.op, g.inputs = "XNOR", list(child.inputs)
                        changed = True
                        continue
                    if child.op == "XNOR":
                        g.op, g.inputs = "XOR", list(child.inputs)
                        changed = True
                        continue

            if ins != g.inputs:
                g.inputs = ins
                changed = True

        if repl:
            remap_all(repl)

        # 2. Common Subexpression Elimination (CSE)
        seen: dict[tuple[str, tuple[int, ...]], int] = {}
        cse_repl: dict[int, int] = {}
        for out in sorted(nl.gates.keys()):
            g = nl.gates[out]
            if g.op in ("ANDN", "MUX"):
                key = (g.op, tuple(g.inputs))
            else:
                key = (g.op, tuple(sorted(g.inputs)))
            if key in seen:
                cse_repl[out] = seen[key]
                changed = True
            else:
                seen[key] = out
        if cse_repl:
            remap_all(cse_repl)

        # 3. Dead Code Elimination (DCE) across gates and macros
        macro_by_out: dict[int, MacroInst] = {}
        for m in nl.macros:
            for onet in m.all_output_nets():
                macro_by_out[onet] = m

        live_nets: set[int] = set()
        live_macros: set[int] = set()
        stack: list[int] = []
        for _, bits in nl.outputs:
            stack.extend(bits)
        for d in nl.dffs:
            stack.append(d.d)
            stack.append(d.clk)
        while stack:
            cur = stack.pop()
            if cur in live_nets:
                continue
            live_nets.add(cur)
            g = nl.gates.get(cur)
            if g is not None:
                stack.extend(g.inputs)
            elif cur in macro_by_out:
                m = macro_by_out[cur]
                if m.id not in live_macros:
                    live_macros.add(m.id)
                    stack.extend(m.all_input_nets())

        dead_gates = [out for out in nl.gates if out not in live_nets]
        if dead_gates:
            for out in dead_gates:
                nl.gates.pop(out)
            changed = True
        if len(live_macros) != len(nl.macros):
            nl.macros = [m for m in nl.macros if m.id in live_macros]
            changed = True

        if not changed:
            break

    ordered, depth = topo_sort(nl)
    return ordered, OptStats(
        gates_before=gates_before,
        gates_after=len(nl.gates),
        dffs=len(nl.dffs),
        macros=len(nl.macros),
        logic_depth=depth,
    )


def topo_sort(nl: Netlist) -> tuple[list[Node], int]:
    """Return topologically sorted Gate/MacroInst list and max logic depth."""
    # Map net -> producing node key: ("g", out) or ("m", macro_id)
    producer: dict[int, tuple[str, int]] = {}
    nodes: dict[tuple[str, int], Node] = {}
    for out, g in nl.gates.items():
        k = ("g", out)
        nodes[k] = g
        producer[out] = k
    for m in nl.macros:
        k = ("m", m.id)
        nodes[k] = m
        for onet in m.all_output_nets():
            producer[onet] = k

    indeg: dict[tuple[str, int], int] = {k: 0 for k in nodes}
    dependents: dict[tuple[str, int], list[tuple[str, int]]] = {k: [] for k in nodes}

    for k, node in nodes.items():
        ins = set(node.inputs if isinstance(node, Gate) else node.all_input_nets())
        preds: set[tuple[str, int]] = set()
        for x in ins:
            pk = producer.get(x)
            if pk is not None:
                preds.add(pk)
        indeg[k] = len(preds)
        for pk in preds:
            dependents[pk].append(k)

    depth: dict[tuple[str, int], int] = {}
    heap: list[tuple[int, str, int]] = []
    for k, d in indeg.items():
        if d == 0:
            depth[k] = 1
            heapq.heappush(heap, (1, k[0], k[1]))

    ordered: list[Node] = []
    while heap:
        _, kind, nid = heapq.heappop(heap)
        k = (kind, nid)
        ordered.append(nodes[k])
        for nxt in dependents[k]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                nnode = nodes[nxt]
                nins = nnode.inputs if isinstance(nnode, Gate) else nnode.all_input_nets()
                nd = 1 + max((depth.get(producer[x], 0) for x in nins if x in producer), default=0)
                depth[nxt] = nd
                heapq.heappush(heap, (nd, nxt[0], nxt[1]))

    if len(ordered) != len(nodes):
        raise RSLError("Combinational feedback loop detected in netlist")

    return ordered, max(depth.values(), default=0)
