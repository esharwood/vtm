"""Teaches the voice-to-notes model (voice2inst/hear.py).

Usage: python -m tools.train_hearer HUMTRANS_FOLDER CHILDREN_FOLDER OUT.pt [--settings hearer.toml] [--start-from model.pt]

The folders come from tools/prepare_hearer.py. Everything adjustable is in hearer.toml.

Two HumTrans singers are never trained on. After each round the model is tried
on them, the best version is kept, and at the end the cut-off points for
"a note starts here" can be chosen on them too. Vocadito is not touched here.
"""

import argparse
import time
import tomllib
from itertools import product
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tools.score_notes import score
from voice2inst.hear import BANDS, DECODE, LOW, PITCHES, ROWS, STEPS, Hearer, to_notes

HELD_OUT = ("F05", "M05")


def load(files):
    """All recordings end to end, with the notes' times moved to match."""
    room = sum(f.stat().st_size for f in files) // (ROWS + BANDS) + 1  # reserved once, as two copies would not fit in memory
    seen, notes, at = np.empty((room, ROWS + BANDS), np.uint8), [], 0
    for f in files:
        d = np.load(f)
        n = d["notes"].copy()
        n[:, :2] = n[:, :2] * 100 + at
        notes.append(n)
        picture = d["seen"]
        seen[at : at + len(picture)] = picture
        at += len(picture)
    return seen[:at], np.concatenate(notes)


class Clips:
    def __init__(self, seen, notes, rng, practice, variety):
        self.seen, self.notes, self.rng, self.v = seen, notes, rng, variety
        self.length = int(practice["clip_seconds"] * 100)

    def bend(self, fine, notes):
        """Slides parts of the picture up or down, to teach the difference between two things.

        Slurs: a held note becomes two or more joined ones, with no new syllable. These count as notes.
        Wobbles: a scoop into a note, a tiny flick away and back, or vibrato. These do not.
        People singing "da da da" rarely do either, but real songs are full of both.
        """
        rng, out, slide = self.rng, [], np.zeros(len(fine))
        for s, e, p in notes:
            if p <= 0 or s < 0 or e > len(fine) or e - s < 14:
                out.append((s, e, p))
                continue
            t = np.arange(int(s), int(e))
            edges, moves = [s, e], [0]
            if e - s >= 24 and rng.random() < self.v["slurs"]:
                parts = min(int(rng.integers(2, 5)), int((e - s) // 11))
                room = (e - s) - 10 * parts
                cuts = s + 10 * np.arange(1, parts) + np.sort(rng.uniform(0, room, parts - 1))
                was = 0
                for c in cuts:
                    step = rng.choice([1, 1, 2, 2, 2, 3, 4, 5]) * rng.choice([-1, 1])
                    if abs(was + step) > 7:
                        step = -step
                    slide[t] += step / (1 + np.exp(-(t - c) / rng.uniform(0.4, 2.0)))
                    was += step
                    moves.append(was)
                edges = [s, *cuts, e]
            out += [(i, j, p + m) for i, j, m in zip(edges, edges[1:], moves)]
            if rng.random() < self.v["wobbles"]:
                i = int(rng.integers(len(moves)))
                a, b = edges[i], edges[i + 1]
                size = rng.choice([-1, 1])
                kind = rng.integers(3)
                if kind == 0:
                    slide[t] += np.where((t >= a) & (t < b), size * rng.uniform(0.7, 2.5) * np.exp(-(t - a) / rng.uniform(1, 3)), 0)
                elif kind == 1:
                    # Small and brief: anything longer or wider can be a real, quick note.
                    width = rng.uniform(0.8, 1.5)
                    slide[t] += size * rng.uniform(0.4, 1.0) * np.exp(-0.5 * ((t - rng.uniform(a + 5, max(b - 5, a + 6))) / width) ** 2)
                else:
                    slide[t] += rng.uniform(0.3, 0.9) * np.sin(2 * np.pi * rng.uniform(4.5, 7) / 100 * (t - a)) * np.clip((t - a) / 15, 0, 1) * (t < b)
        rows = np.arange(ROWS) - np.round(slide * STEPS).astype(int)[:, None]
        bent = np.where((rows >= 0) & (rows < ROWS), np.take_along_axis(fine, rows.clip(0, ROWS - 1), 1), 0)
        return bent, np.array(out, np.float32).reshape(-1, 3)

    def one(self):
        rng, v, n = self.rng, self.v, self.length
        speed = np.exp(rng.uniform(-1, 1) * np.log1p(v["speed"]))
        span = int(n * speed) + 2
        a = int(rng.integers(0, len(self.seen) - span))
        x = self.seen[a + np.round(np.arange(n) * speed).astype(int)].astype(np.float32) / 255
        lo, hi = np.searchsorted(self.notes[:, 1], a), np.searchsorted(self.notes[:, 0], a + span)
        notes = self.notes[lo:hi].copy()
        notes[:, :2] = (notes[:, :2] - a) / speed

        move = int(rng.integers(-v["pitch"] * STEPS, v["pitch"] * STEPS + 1))
        x[:, :ROWS], notes = self.bend(x[:, :ROWS], notes)
        fine = np.zeros((n, ROWS), np.float32)
        fine[:, max(move, 0) : ROWS + min(move, 0)] = x[:, max(-move, 0) : ROWS - max(move, 0)]
        fast = x[:, ROWS:]
        tilt = rng.uniform(-1, 1) * v["tone"] / 80
        fine, fast = fine + tilt * np.linspace(-1, 1, ROWS), fast + tilt * np.linspace(-0.5, 1, BANDS)
        if rng.random() < v["echo"]:
            fade, level = rng.uniform(0.01, 0.04), rng.uniform(0.1, 0.3)  # drop per frame and size, on the 0..1 = 80 dB scale
            for part in (fine, fast):
                tail = part[0] - level
                for t in range(1, n):
                    tail = np.maximum(tail - fade, part[t - 1] - level)
                    np.maximum(part[t], tail, out=part[t])
        if rng.random() < v["noise"]:
            floor = rng.uniform(0.1, 0.5)
            for part in (fine, fast):
                hiss = floor + rng.normal(0, 0.05, part.shape).astype(np.float32)
                np.maximum(part, hiss, out=part)
        x = np.clip(np.concatenate([fine, fast], 1) + rng.uniform(-0.08, 0.04), 0, 1)

        sung, start = np.zeros(n, np.float32), np.zeros(n, np.float32)
        pitch = np.full(n, -1.0, np.float32)
        for s, e, p in notes:
            i, j = int(round(s)), int(round(e))
            sung[max(i, 0) : max(j, 0)] = 1
            for d, w in ((-2, 0.3), (-1, 0.8), (0, 1.0), (1, 0.8), (2, 0.3)):
                if 0 <= i + d < n:
                    start[i + d] = max(start[i + d], w)
            row = (p - LOW) * STEPS + move
            if p > 0 and 0 <= row < PITCHES:
                pitch[max(i, 0) : max(j, 0)] = row
        return x.astype(np.float32), sung, start, pitch


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, sources, shares, settings):
        self.sources, self.shares, self.s = sources, shares, settings

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([info.id if info else 0, int(time.time())])
        clips = [Clips(*src, rng, self.s["practice"], self.s["variety"]) for src in self.sources]
        while True:
            yield clips[rng.choice(len(clips), p=self.shares)].one()


def blend(old, new, n):
    """A running average of the model, which is steadier than its latest state. Early on it follows quickly."""
    keep = min(0.998, (1 + n) / (10 + n))
    return keep * old + (1 - keep) * new if old.is_floating_point() else new


def losses(model, batch):
    x, sung, start, pitch = batch
    a, b, c = model(x)
    known = pitch >= 0
    rows = torch.arange(PITCHES)
    want = torch.exp(-0.5 * ((rows - pitch[known][:, None]) / 0.8) ** 2)
    want = want / want.sum(1, keepdim=True)
    return dict(
        sung=F.binary_cross_entropy_with_logits(a, sung),
        start=F.binary_cross_entropy_with_logits(b, start, pos_weight=torch.tensor(3.0)),
        pitch=-(want * F.log_softmax(c[known], -1)).sum(1).mean(),
    )


@torch.no_grad()
def hear_all(model, takes):
    model.eval()
    out = []
    for seen, _ in takes:
        a, b, c = model(torch.from_numpy(seen)[None].float() / 255)
        out.append((a[0].sigmoid().numpy(), b[0].sigmoid().numpy(), c[0].softmax(-1).numpy()))
    model.train()
    return out


def marks(heard, takes, decode):
    return np.nanmean([score(notes, to_notes(*h, decode)) for h, (_, notes) in zip(heard, takes)], 0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("humtrans", type=Path)
    p.add_argument("children", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--settings", type=Path, default=Path(__file__).parent.parent / "hearer.toml")
    p.add_argument("--start-from", type=Path)
    a = p.parse_args()
    s = tomllib.loads(a.settings.read_text())
    practice = s["practice"]

    files = sorted(a.humtrans.glob("*.npz"))
    train = [f for f in files if f.name[:3] not in HELD_OUT]
    held = [f for f in files if f.name[:3] in HELD_OUT]
    takes = []
    for f in held[:: max(len(held) // 80, 1)]:
        d = np.load(f)
        if (d["notes"][:, 2] > 0).all():
            takes.append((d["seen"], d["notes"]))
    # The same takes again with slurs and wobbles, so those count when choosing the best version and its cut-off points.
    bender = Clips(None, None, np.random.default_rng(0), practice, dict(slurs=0.5, wobbles=0.5))
    for seen, notes in takes[::2]:
        fine, bent = bender.bend(seen[:, :ROWS], np.column_stack([notes[:, :2] * 100, notes[:, 2]]))
        takes.append((np.concatenate([fine.astype(np.uint8), seen[:, ROWS:]], 1), np.column_stack([bent[:, :2] / 100, bent[:, 2]])))
    share = practice["children_songs"]
    sources = [load(train), load(sorted(a.children.glob("*.npz")))]
    print(f"{len(sources[0][0]) / 360000:.1f} h of da-da-da, {len(sources[1][0]) / 360000:.1f} h of songs, trying it on {len(takes)} takes by unheard singers", flush=True)
    stream = Stream(sources, [1 - share, share], s)
    # The helpers share the recordings' memory, so this needs a system that can fork (Mac and Linux).
    loader = iter(torch.utils.data.DataLoader(stream, practice["batch"], num_workers=2, prefetch_factor=6, multiprocessing_context="fork"))

    torch.manual_seed(0)
    model = Hearer(**s["size"])
    if a.start_from:
        old, new = torch.load(a.start_from, weights_only=True)["weights"], model.state_dict()
        for k, v in old.items():  # an older, narrower version still fits: what it lacks starts at zero
            if v.shape != new[k].shape:
                wide = torch.zeros_like(new[k])
                wide[tuple(slice(n) for n in v.shape)] = v.float()
                v = wide
            new[k] = v.to(new[k].dtype)
        model.load_state_dict(new)
    print(f"{sum(q.numel() for q in model.parameters()):,} numbers to learn", flush=True)
    steady = torch.optim.swa_utils.AveragedModel(model, avg_fn=blend, use_buffers=True)
    opt = torch.optim.AdamW(model.parameters(), practice["learning_rate"], weight_decay=0.01)
    begun, step, best, tally, due = time.time(), 0, -1, {}, 5
    limit = practice["minutes"]
    while True:
        spent = (time.time() - begun) / 60
        if spent > limit:
            break
        for g in opt.param_groups:
            g["lr"] = practice["learning_rate"] * min(1, (step + 1) / 200) * max(0.02, 0.5 + 0.5 * np.cos(np.pi * spent / limit))
        each = losses(model, next(loader))
        loss = sum(s["listening"][k] * v for k, v in each.items())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        steady.update_parameters(model)
        step += 1
        for k, v in each.items():
            tally[k] = tally.get(k, 0) + v.item()
        if spent > due or spent > limit - 0.02:
            due += 5
            got = marks(hear_all(steady.module, takes), takes, DECODE)
            print(f"{spent:5.0f} min, step {step}: " + ", ".join(f"{k} {v / max(step - tally.get('_', 0), 1):.3f}" for k, v in tally.items() if k != "_")
                  + f" | right {got[0]:.3f}, starts {got[2]:.3f}, pitch {got[3]:.3f}, missed {got[5]:.3f}, extra {got[6]:.3f}", flush=True)
            tally = {"_": step}
            if got[0] > best:
                best = got[0]
                torch.save(dict(size=model.size, weights=steady.module.state_dict(), settings=s), a.out)

    saved = torch.load(a.out, weights_only=True)
    model.load_state_dict(saved["weights"])
    heard = hear_all(model, takes)
    fixed = s["cutoffs"]
    options = [dict(DECODE, start=fixed["start"], sung=fixed["sung"])] if not fixed["automatic"] else [dict(DECODE, start=x, sung=y) for x, y in product((0.2, 0.3, 0.4, 0.5, 0.6, 0.7), (0.3, 0.4, 0.5, 0.6))]
    results = [(marks(heard, takes, o)[0], o) for o in options]
    top, saved["decode"] = max(results, key=lambda r: r[0])
    saved["weights"] = {k: v.half() if v.is_floating_point() else v for k, v in saved["weights"].items()}
    torch.save(saved, a.out)
    print(f"Best cut-off points {saved['decode']}: right {top:.3f}. Saved {a.out}")


if __name__ == "__main__":
    main()
