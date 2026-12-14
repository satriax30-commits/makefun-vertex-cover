import os


def _max_matching(left, right, adj):
    """Kuhn augmenting-path matching. left/right are bitmasks of the two
    colour classes of one bipartite component; adj[v] is the neighbour mask
    (restricted to active vertices). Returns the size of a maximum matching,
    which by Koenig's theorem equals the minimum vertex cover of the part."""
    verts = []
    m = left
    while m:
        b = m & -m
        m ^= b
        verts.append(b.bit_length() - 1)
    match_r = {}
    seen = set()

    def aug(u):
        nb = adj[u] & right
        while nb:
            b = nb & -nb
            nb ^= b
            w = b.bit_length() - 1
            if w in seen:
                continue
            seen.add(w)
            if w not in match_r or aug(match_r[w]):
                match_r[w] = u
                return True
        return False

    size = 0
    for u in verts:
        seen.clear()
        if aug(u):
            size += 1
    return size


def _mis_size(g, k):
    """Size of a maximum independent set of a k-vertex graph given by
    adjacency masks g[i] (bit i cleared, neighbours only inside 0..k-1).
    Branch and bound in the style of Tomita's MCS, run on the complement:
    a colour class is a clique of g, so the number of colours bounds the
    independent set from above. Pure bit operations on Python ints."""
    full = (1 << k) - 1
    # complement neighbours (excluding self)
    c = [full ^ (1 << i) ^ g[i] for i in range(k)]
    # adjacency keyed by single-bit ints: the hot loops below index by
    # the bit itself and never call bit_length()
    gd = {1 << i: g[i] for i in range(k)}
    cd = {1 << i: c[i] for i in range(k)}
    # greedy seed: repeatedly take a lowest-degree vertex left
    best = 0
    p = full
    while p:
        bi = 0
        bd = k + 1
        t = p
        while t:
            b = t & -t
            t ^= b
            d = (p & gd[b]).bit_count()
            if d < bd:
                bd = d
                bi = b
        best += 1
        p &= ~bi
        p &= ~gd[bi]

    def expand(P, cur):
        nonlocal best
        # forced move: a vertex with at most one neighbour left inside P
        # belongs to some maximum independent set; take it (and drop the
        # neighbour, if any) without branching.
        chk = P
        while chk:
            b = chk & -chk
            chk ^= b
            if not (P & b):
                continue
            nb = P & gd[b]
            if not (nb & (nb - 1)):
                cur += 1
                P ^= b | nb
                if nb:
                    chk |= P & gd[nb]
        pc = P.bit_count()
        if cur + pc <= best:
            return
        if pc == 0:
            best = cur
            return
        if pc <= 2:
            if pc == 1:
                cur += 1
            else:
                b = P & -P
                if gd[b] & (P ^ b):
                    cur += 1
                else:
                    cur += 2
            if cur > best:
                best = cur
            return
        kmin = best - cur
        if pc == kmin + 1:
            # if P is independent it is all taken; otherwise keep going
            t = P
            indep = True
            while t:
                b = t & -t
                t ^= b
                if P & gd[b]:
                    indep = False
                    break
            if indep:
                best = cur + pc
                return
        # greedy colouring of P into cliques of g; colours past kmin are
        # the only ones that can still beat best, branched highest first.
        # rem_n tracks |rem| without a bit_count per colour class.
        rem = P
        rem_n = pc
        bv = []
        col = 0
        while rem:
            if col + rem_n <= kmin:
                return
            col += 1
            av = rem
            if col <= kmin:
                while av:
                    b = av & -av
                    rem ^= b
                    rem_n -= 1
                    av &= gd[b]
            else:
                while av:
                    b = av & -av
                    rem ^= b
                    rem_n -= 1
                    bv.append((b, col))
                    av &= gd[b]
        cand = P
        for i in range(len(bv) - 1, -1, -1):
            b, co = bv[i]
            if cur + co <= best:
                break
            cand ^= b
            expand(cand & cd[b], cur + 1)

    expand(full, 0)
    return best


def _solve_graph(n, adj, forced):
    """Minimum vertex cover size of one graph. adj[v] is the neighbour mask
    of v (bit v cleared); forced marks vertices already known to be in the
    cover (self-loops, which the brief rules out but we tolerate)."""
    ans = forced.bit_count()
    act = ((1 << n) - 1) ^ forced
    adj = adj[:]
    for v in range(n):
        adj[v] &= act
    # ---- kernelization: degree 0/1/2 rules + closed-neighbourhood
    # dominance, repeated until nothing changes. All rules are exact:
    # deg-1 takes the neighbour; deg-2 triangle takes both neighbours;
    # deg-2 fold merges the two non-adjacent neighbours (+1); dominance
    # N[u] subset of N[w] puts w in some minimum cover.
    while True:
        changed = False
        m = act
        while m:
            b = m & -m
            m ^= b
            if not (act & b):
                continue
            v = b.bit_length() - 1
            av = adj[v]
            d = av.bit_count()
            if d == 0:
                act ^= b
                changed = True
            elif d == 1:
                u = av.bit_length() - 1
                ub = 1 << u
                rm = b | ub
                ans += 1
                act &= ~rm
                nb = adj[u]
                adj[v] = 0
                adj[u] = 0
                while nb:
                    xb = nb & -nb
                    nb ^= xb
                    adj[xb.bit_length() - 1] &= ~rm
                changed = True
            elif d == 2:
                bu = av & -av
                bw = av ^ bu
                u = bu.bit_length() - 1
                w = bw.bit_length() - 1
                if adj[u] & bw:
                    # triangle: both neighbours join the cover
                    rm = b | av
                    ans += 2
                    act &= ~rm
                    nb = adj[u] | adj[w]
                    adj[v] = 0
                    adj[u] = 0
                    adj[w] = 0
                    while nb:
                        xb = nb & -nb
                        nb ^= xb
                        adj[xb.bit_length() - 1] &= ~rm
                else:
                    # fold: merge u and w into u, cover grows by one
                    rm = b | bw
                    ans += 1
                    nu = (adj[u] | adj[w]) & ~(rm | bu)
                    adj[u] = nu
                    adj[v] = 0
                    adj[w] = 0
                    act &= ~rm
                    nb = nu
                    while nb:
                        xb = nb & -nb
                        nb ^= xb
                        adj[xb.bit_length() - 1] = (
                            adj[xb.bit_length() - 1] & ~rm
                        ) | bu
                changed = True
        if not act:
            return ans
        if changed:
            continue
        # dominance: closed neighbourhood of u inside that of w -> w in
        m = act
        fired = False
        while m and not fired:
            bu = m & -m
            m ^= bu
            u = bu.bit_length() - 1
            cu = adj[u] | bu
            nb = adj[u]
            while nb and not fired:
                bw = nb & -nb
                nb ^= bw
                w = bw.bit_length() - 1
                if not (cu & ~(adj[w] | bw)):
                    ans += 1
                    act ^= bw
                    nw = adj[w]
                    adj[w] = 0
                    while nw:
                        xb = nw & -nw
                        nw ^= xb
                        adj[xb.bit_length() - 1] &= ~bw
                    fired = True
        if fired:
            continue
        break
    # ---- split into connected components; solve each apart
    rem = act
    while rem:
        s = rem & -rem
        comp = s
        c0 = s
        c1 = 0
        q0 = s
        q1 = 0
        bip = True
        while q0 or q1:
            while q0:
                b = q0 & -q0
                q0 ^= b
                nb = adj[b.bit_length() - 1]
                if nb & c0:
                    bip = False
                nx = nb & ~comp
                comp |= nx
                c1 |= nx
                q1 |= nx
            while q1:
                b = q1 & -q1
                q1 ^= b
                nb = adj[b.bit_length() - 1]
                if nb & c1:
                    bip = False
                nx = nb & ~comp
                comp |= nx
                c0 |= nx
                q0 |= nx
        rem ^= comp
        k = comp.bit_count()
        if bip:
            ans += _max_matching(c0, c1, adj)
            continue
        total = 0
        mm = comp
        while mm:
            b = mm & -mm
            mm ^= b
            total += (adj[b.bit_length() - 1] & comp).bit_count()
        if total == k * (k - 1):
            ans += k - 1
            continue
        # remap the component to positions 0..k-1 and run the search
        verts = []
        mm = comp
        while mm:
            b = mm & -mm
            mm ^= b
            verts.append(b.bit_length() - 1)
        pos = {v: i for i, v in enumerate(verts)}
        g = [0] * k
        for i, v in enumerate(verts):
            av = adj[v] & comp
            mask = 0
            while av:
                b = av & -av
                av ^= b
                mask |= 1 << pos[b.bit_length() - 1]
            g[i] = mask
        ans += k - _mis_size(g, k)
    return ans


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = os.listdir(in_dir)
    in_name = next((x for x in names if x.endswith(".in")), names[0])
    with open(os.path.join(in_dir, in_name), "rb") as f:
        nums = list(map(int, f.read().split()))
    idx = 0
    t = nums[idx]
    idx += 1
    out = []
    for _ in range(t):
        n = nums[idx]
        m = nums[idx + 1]
        idx += 2
        adj = [0] * n
        forced = 0
        for _ in range(m):
            u = nums[idx]
            v = nums[idx + 1]
            idx += 2
            if u == v:
                forced |= 1 << u
            else:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        out.append(str(_solve_graph(n, adj, forced)))
    stem = in_name[:-3] if in_name.endswith(".in") else in_name
    with open(os.path.join(out_dir, stem + ".out"), "w") as f:
        f.write("\n".join(out))
        f.write("\n")


main()
