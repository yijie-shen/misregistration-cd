#!/usr/bin/env python3
"""G3. check/summary are CPU-only. Only train/eval use CUDA, one process per invocation."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

sys.dont_write_bytecode = True
import numpy as np

from metrics import (ARMS, N, N_HASH, SEEDS, SIDE, decision, offsets, require, run_scores,
                     shift_counts, tp_fp_fn, validate_baselines, validate_counts, window)

HERE = Path(__file__).resolve().parent
TRAIN = "train_levir/data/train-00000-of-00001-737f96f51caac8cd.parquet"
TRAIN_SHA = "34767bb0a610ad29b09ba4f7b0f51147d7aee89035055782aa0db5d4a52b051a"
CONFIG_SHA = "07da3ca5e7197f913e55dfda2e69e1c1ac2375338dd5b3512de0105077359ef9"
L3 = "analysis_20261211/j2/l3_fixed_shift.jsonl"
LOCK = {
    L3: "4390f5ab91ff091574abdf363437d857aebac9e51c970ad2f3042aaaff7bc48c",
    "analysis_20261211/train_j2.py": "2110c5594bdbb3fe5dc3bbbc1411146f7c85038a6f1aeacf567955ebf2df75da",
    "analysis_20261211/l3_fixed_shift.py": "f7343a0b636e84d90b7828480b62a6ee79d2b3f7a2cac6198ad722f4225c9e89",
    "analysis_20261211/e0_run.py": "04b013e11e0ef3922dc92e287abf39d536e77ef385045b25f4445fbf36db4ea1",
    "analysis_20261211/predictors.py": "dfd61f09a514206d1445b1fde091c2886aac47349807c26c54e2fa0d360ca9a2",
    "scripts/nrcd_rescore.py": "2bf00e7481b1127865a85e87efe4f1f961179888a43a27cc5ccf83268af30cc5",
    "scripts/run_conditions.py": "e00e17575f661f0f90253d470843da244d01d887c2010daa618eb6fe9425466d",
}
EPOCHS, TILES, BATCH = 100, 7120, 16
RECIPE = dict(model="BIT", dataset="LEVIR", train_tiles=TILES, epochs=EPOCHS, batch=BATCH,
              shift=[8, 0], p_shift=1.0, common_ignore="left 8 columns", optimizer="Adam",
              lr=1e-4, loss="cross_entropy(ignore_index=255)", scheduler=None,
              input="float32 / 255", eval_batch=32, eval_side=SIDE)
WEIGHTS = Path("weights/BIT")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path, digest):
    require(sha(path) == digest, f"SHA-256 mismatch: {path}")


def atomic(path, write):
    tmp = path.with_name("." + path.name + ".part")
    with tmp.open("wb") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def save_json(path, obj):
    raw = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    atomic(path, lambda f: f.write(raw))


def read(path):
    return json.loads(path.read_text())


@contextmanager
def exclusive(directory):
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def names_for(files):
    return [f"{name}#{i}" for name in files for i in range(16)]


def inventory(root):
    from PIL import Image
    names = None
    h = hashlib.sha256()
    for sub in ("A", "B", "label"):
        d = root / sub
        files = sorted(p.name for p in d.glob("*.png") if not p.name.startswith("._"))
        if names is None:
            names = files
        require(files == names and len(files) == 128, f"LEVIR test roster mismatch: {d}")
        for name in files:
            with Image.open(d / name) as im:
                require(im.size == (1024, 1024), f"wrong test dimensions: {d / name}")
            h.update(f"{sub}/{name}\0{sha(d / name)}\n".encode())
    return {"names": names, "files_sha256": h.hexdigest()}


def code_lock():
    return {p: sha(HERE / p) for p in ("g3.py", "metrics.py", "verify.py")}


def ucd_lock(ucd):
    require((ucd / "models/BIT/BIT_test.py").is_file(), "missing UCD BIT constructor")
    return {str(p.relative_to(ucd)): sha(p) for p in sorted((ucd / "models").rglob("*.py"))
            if not p.name.startswith("._")}


def legacy_rows(source):
    verify(source / L3, LOCK[L3])
    raw = [json.loads(line) for line in (source / L3).read_text().splitlines() if line]
    rows = sorted((r for r in raw if r["tag"] in N_HASH), key=lambda r: r["tag"])
    validate_baselines(rows)
    return rows


def check(args):
    """No model imports or inference. Preserve the original, unrounded L3 BIT N rows."""
    for name, digest in LOCK.items():
        verify(args.source / name, digest)
    verify(args.work / TRAIN, TRAIN_SHA)
    verify(args.config, CONFIG_SHA)
    rows = legacy_rows(args.source)
    for r in rows:
        verify(args.work / r["weights"] / "BIT/model.safetensors", r["weights_sha256"])
    inputs = {"recipe": RECIPE, "code": code_lock(), "legacy": LOCK, "ucd": ucd_lock(args.ucd),
              "train_sha256": TRAIN_SHA, "config_sha256": CONFIG_SHA, "N": rows,
              "test": inventory(args.work / "levir_test")}
    with exclusive(args.out):
        if args.inputs.exists():
            require(read(args.inputs) == inputs, "existing inputs changed; no overwrite")
        else:
            save_json(args.inputs, inputs)
    print("CHECKED", args.inputs, sha(args.inputs), flush=True)


def valid_inputs(args):
    info = read(args.inputs)
    require(info["code"] == code_lock() and info["recipe"] == RECIPE and info["legacy"] == LOCK,
            "runner or protocol changed")
    require(info["train_sha256"] == TRAIN_SHA and info["config_sha256"] == CONFIG_SHA, "input digest")
    validate_baselines(info["N"])
    require(len(set(info["test"]["names"])) == 128, "test roster")
    return info


def setup(args, info):
    require(info["ucd"] == ucd_lock(args.ucd), "UCD source changed")
    for name, digest in LOCK.items():
        verify(args.source / name, digest)
    os.environ["NRCD_WORK"] = str(args.work)
    os.environ["NRCD_UCD"] = str(args.ucd)
    sys.path[:0] = [str(args.source / "analysis_20261211"), str(args.source / "scripts")]
    import torch
    require(torch.cuda.is_available(), "CUDA required for this command")
    if args.gpu_fraction:
        torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    return torch


def runtime(torch):
    return dict(torch=str(torch.__version__), cuda=str(torch.version.cuda),
                cudnn=torch.backends.cudnn.version(), device=torch.cuda.get_device_name(0),
                numpy=str(np.__version__), python=sys.version.split()[0])


def run_dir(out, arm, seed):
    require(arm in ARMS and seed in SEEDS, "bad run key")
    return out / "runs" / f"BIT_{arm}_s{seed}"


def tensor_digest(state):
    h = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        array = tensor.detach().cpu().contiguous().numpy()
        h.update(f"{key}\0{array.dtype}\0{array.shape}\0".encode())
        h.update(array.tobytes())
    return h.hexdigest()


def train_targets(xb, y, moving, shift):
    """J2 shift, batched. The only arm-dependent operation is translating the label."""
    xb = shift(xb, 8, 0)
    target = shift(y, 8, 0) if moving else y.clone()
    target[..., :8] = 255
    return xb, target


def save_checkpoint(torch, d, identity, log, net, opt, generator):
    # Replace the pointer last. On interruption the old checkpoint remains usable.
    pointer = d / "resume.json"
    slot = 1 - read(pointer)["slot"] if pointer.exists() else 0
    state = np.random.get_state()
    payload = dict(identity=identity, epochs=log, net=net.state_dict(), optimizer=opt.state_dict(),
                   generator=generator.get_state(), python_rng=random.getstate(),
                   numpy_rng=(state[0], state[1].tolist(), *state[2:]),
                   cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
    path = d / f"resume-{slot}.pt"
    atomic(path, lambda f: torch.save(payload, f))
    save_json(pointer, dict(slot=slot, epoch=len(log), sha256=sha(path)))


def resume(torch, d, identity, net, opt, generator):
    if not (d / "resume.json").exists():
        return []
    pointer = read(d / "resume.json")
    require(pointer["slot"] in (0, 1), "bad checkpoint pointer")
    path = d / f"resume-{pointer['slot']}.pt"
    verify(path, pointer["sha256"])
    payload = torch.load(path, map_location="cpu", weights_only=True)
    require(payload["identity"] == identity, "resume identity changed")
    log = payload["epochs"]
    validate_epochs(log, pointer["epoch"])
    net.load_state_dict(payload["net"], strict=True)
    opt.load_state_dict(payload["optimizer"])
    generator.set_state(payload["generator"])
    random.setstate(payload["python_rng"])
    np.random.set_state(payload["numpy_rng"])
    torch.set_rng_state(payload["cpu_rng"])
    torch.cuda.set_rng_state(payload["cuda_rng"])
    print("RESUME", len(log), flush=True)
    return log


def validate_epochs(log, expected=EPOCHS):
    require(len(log) == expected and 1 <= expected <= EPOCHS, "incomplete epochs")
    for i, row in enumerate(log, 1):
        require(row["epoch"] == i and row["steps"] == TILES // BATCH and
                math.isfinite(row["loss"]) and len(row["permutation_sha256"]) == 64, "bad epoch log")


def verified_train(d, arm, seed, inputs_sha, records_only=False):
    done = read(d / "train.done.json")
    ident = done["identity"]
    require(ident["arm"] == arm and ident["seed"] == seed and ident["inputs_sha256"] == inputs_sha,
            "wrong trained run")
    w = d / WEIGHTS
    verify(w / "train_log.json", done["log_sha256"])
    log = read(w / "train_log.json")
    require(log["identity"] == ident and log["recipe"] == RECIPE, "training log mismatch")
    validate_epochs(log["epochs"])
    if not records_only:
        verify(w / "model.safetensors", done["weights_sha256"])
        verify(w / "config.json", CONFIG_SHA)
    return done, log["epochs"]


def train(args, info):
    arm, seed = args.arm, args.seed
    d = run_dir(args.out, arm, seed)
    inputs_sha = sha(args.inputs)
    with exclusive(d):
        if (d / "train.done.json").exists():
            verified_train(d, arm, seed, inputs_sha)
            print("VERIFIED existing final", d)
            return
        verify(args.work / TRAIN, TRAIN_SHA)
        verify(args.config, CONFIG_SHA)
        torch = setup(args, info)
        from safetensors.torch import save_file
        j2 = importlib.import_module("train_j2")
        require(j2.TRAIN == args.work / TRAIN and j2.UCD == args.ucd, "wrong J2 input roots")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        A, B, Y = j2.load_split(j2.TRAIN)
        require(A.shape == B.shape == (TILES, 256, 256, 3) and Y.shape == (TILES, 256, 256)
                and A.dtype == B.dtype == np.uint8 and Y.dtype == bool, "A7 split")
        device = torch.device("cuda")
        net = j2.build("BIT").to(device).train()
        identity = dict(arm=arm, seed=seed, inputs_sha256=inputs_sha, runtime=runtime(torch),
                        init_sha256=tensor_digest(net.state_dict()))
        opt = torch.optim.Adam(net.parameters(), lr=1e-4)
        generator = torch.Generator().manual_seed(seed)
        epochs = resume(torch, d, identity, net, opt, generator)
        print("TRAIN", json.dumps(identity), flush=True)
        for epoch in range(len(epochs) + 1, EPOCHS + 1):
            start = time.monotonic()
            perm = torch.randperm(TILES, generator=generator).numpy()
            losses = []
            for i in range(0, TILES, BATCH):
                idx = perm[i:i + BATCH]
                xa = torch.from_numpy(A[idx]).to(device).permute(0, 3, 1, 2).float() / 255
                xb = torch.from_numpy(B[idx]).to(device).permute(0, 3, 1, 2).float() / 255
                y = torch.from_numpy(Y[idx]).to(device).long()
                xb, target = train_targets(xb, y, arm == "moving", j2.shift)
                out = net(xa, xb)["main_predictions"]
                require(out.shape == (BATCH, 2, 256, 256), "BIT head")
                loss = torch.nn.functional.cross_entropy(out, target, ignore_index=255)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(loss.item())
                require(math.isfinite(losses[-1]), f"nonfinite loss at {epoch}/{i}")
            row = dict(epoch=epoch, loss=float(np.mean(losses)), seconds=time.monotonic() - start,
                       permutation_sha256=hashlib.sha256(perm.tobytes()).hexdigest(),
                       steps=len(losses), peak_cuda_bytes=torch.cuda.max_memory_allocated())
            epochs.append(row)
            if epoch % args.save_every == 0 or epoch == EPOCHS:
                save_checkpoint(torch, d, identity, epochs, net, opt, generator)
            print(json.dumps(row), flush=True)
        validate_epochs(epochs)
        w = d / WEIGHTS
        w.mkdir(parents=True, exist_ok=True)
        staged = w / ".model.part"
        save_file({"CD_model." + k: v.detach().cpu().contiguous()
                   for k, v in net.state_dict().items()}, str(staged))
        staged.replace(w / "model.safetensors")
        atomic(w / "config.json", lambda f: f.write(args.config.read_bytes()))
        verify(w / "config.json", CONFIG_SHA)
        save_json(w / "train_log.json", dict(identity=identity, epochs=epochs, recipe=RECIPE))
        save_json(d / "train.done.json", dict(identity=identity, log_sha256=sha(w / "train_log.json"),
                                              weights_sha256=sha(w / "model.safetensors")))
        verified_train(d, arm, seed, inputs_sha)
        print("TRAINED", d, flush=True)


def load_test(root, info):
    """Use E0's loader per source image serially. Avoid a worker fork after CUDA init."""
    require(inventory(root) == info["test"], "test files changed")
    # Cache both of these from the locked --source before e0_run inserts its own HOME path.
    for module in ("nrcd_rescore", "run_conditions"):
        importlib.import_module(module)
    e0 = importlib.import_module("e0_run")
    require((e0.M0, e0.W, e0.S) == (16, 224, 256), "E0 windows")
    require(np.array_equal(e0.DIRS[e0.directions(N)[8]] * 8, offsets()[:, 2]), "E0 directions")
    A = np.empty((N, 256, 256, 3), np.uint8)
    B = np.empty_like(A)
    Y = np.empty((N, 256, 256), bool)
    for j, name in enumerate(info["test"]["names"]):
        sl = slice(16 * j, 16 * (j + 1))
        a, b, y = e0.load_one((root, name))
        require(len(a) == len(b) == len(y) == 16, name)
        A[sl], B[sl], Y[sl] = a, b, y
    return e0.base, A, B, Y


def eval_one(torch, base, d, done, A, B, Y, names):
    device = torch.device("cuda")
    base.WEIGHTS = d / "weights"
    net, digest, normalize, _ = base.build("BIT", device)
    require(not normalize and digest == done["weights_sha256"] and not net.training, "BIT checkpoint")
    clean = np.empty((N, 3), np.int64)
    shifted = np.empty((N, 3, 8), np.int64)
    packed = np.empty((N, 4, SIDE * SIDE // 8), np.uint8)
    directions = offsets()

    def predict(a, b):
        o = net(a, b)["main_predictions"]
        require(o.shape == (32, 2, SIDE, SIDE) and torch.isfinite(o).all().item(), "BIT logits")
        return (o.argmax(1) == 1).cpu().numpy()

    with torch.inference_mode():
        for s in range(0, N, 32):
            sl = slice(s, s + 32)
            xa = torch.from_numpy(A[sl]).to(device).permute(0, 3, 1, 2).float().div_(255)
            xb = torch.from_numpy(B[sl]).to(device).permute(0, 3, 1, 2).float().div_(255)
            y = Y[sl]
            aw, bw, yw = window(xa), window(xb), window(y)
            pc = predict(aw, bw)
            clean[sl] = tp_fp_fn(pc, yw)
            packed[sl, 0] = np.packbits(pc.reshape(32, -1), axis=1)
            for k in range(3):
                if k < 2:
                    dx, dy = directions[s, k].tolist()
                    bs, ty = window(xb, dx, dy), window(y, dx, dy)
                else:
                    vec = directions[sl, k].tolist()
                    bs = torch.stack([window(x, *v) for x, v in zip(xb, vec)])
                    ty = np.stack([window(t, *v) for t, v in zip(y, vec)])
                ps = predict(aw, bs)
                shifted[sl, k] = shift_counts(ps, yw, ty)
                packed[sl, k + 1] = np.packbits(ps.reshape(32, -1), axis=1)
    validate_counts(clean, shifted)
    atomic(d / "counts.npz", lambda f: np.savez_compressed(
        f, names=np.array(names), directions=directions, clean=clean, shifted=shifted))
    atomic(d / "predictions.npz", lambda f: np.savez_compressed(f, packed=packed))
    record = dict(identity=done["identity"], weights_sha256=digest, runtime=runtime(torch),
                  train_sha256=sha(d / "train.done.json"), counts_sha256=sha(d / "counts.npz"),
                  predictions_sha256=sha(d / "predictions.npz"))
    save_json(d / "eval.done.json", record)


def verified_eval(d, done, names, records_only=False):
    rec = read(d / "eval.done.json")
    require(rec["identity"] == done["identity"] and rec["weights_sha256"] == done["weights_sha256"],
            "wrong evaluated checkpoint")
    verify(d / "train.done.json", rec["train_sha256"])
    verify(d / "counts.npz", rec["counts_sha256"])
    if not records_only:
        verify(d / "predictions.npz", rec["predictions_sha256"])
    with np.load(d / "counts.npz", allow_pickle=False) as data:
        require(data["names"].tolist() == names and np.array_equal(data["directions"], offsets()),
                "wrong tile order or shifts")
        clean, shifted = data["clean"], data["shifted"]
    validate_counts(clean, shifted)
    return rec, clean, shifted


def evaluate(args, info):
    data = None
    names = names_for(info["test"]["names"])
    for seed in SEEDS:
        for arm in ARMS:
            if args.arm and (args.arm, args.seed) != (arm, seed):
                continue
            d = run_dir(args.out, arm, seed)
            require(d.is_dir(), f"missing trained run: {d}")
            with exclusive(d):
                done, _ = verified_train(d, arm, seed, sha(args.inputs))
                if not (d / "eval.done.json").exists():
                    if data is None:
                        torch = setup(args, info)
                        data = load_test(args.work / "levir_test", info)
                    base, A, B, Y = data
                    eval_one(torch, base, d, done, A, B, Y, names)
                verified_eval(d, done, names)
                print("EVALUATED", d, sha(d / "eval.done.json"), flush=True)


def verify_pair(left, right):
    for key in ("init_sha256", "runtime", "seed", "inputs_sha256"):
        require(left[0]["identity"][key] == right[0]["identity"][key], f"unpaired {key}")
    for a, b in zip(left[1], right[1]):
        require(a["permutation_sha256"] == b["permutation_sha256"], "different paired minibatches")


def summary(args, info):
    baseline_sha = hashlib.sha256(json.dumps(info["N"], sort_keys=True).encode()).hexdigest()
    require(baseline_sha == "58542674a11fa5e690a34dce5a5a3171a3d5a985da14d77a61266a17b3f734d8",
            "not the three original L3 BIT N records")
    if not args.records_only:
        for r in info["N"]:
            verify(args.work / r["weights"] / "BIT/model.safetensors", r["weights_sha256"])
    names = names_for(info["test"]["names"])
    scores, receipts = {}, {}
    input_sha = sha(args.inputs)
    reference_areas = None
    for seed in SEEDS:
        pair = []
        for arm in ARMS:
            d = run_dir(args.out, arm, seed)
            trained = verified_train(d, arm, seed, input_sha, args.records_only)
            pair.append(trained)
            rec, clean, shifted = verified_eval(d, trained[0], names, args.records_only)
            areas = np.stack([shifted[..., 0] + shifted[..., 2], shifted[..., 3] + shifted[..., 5]])
            if reference_areas is None:
                reference_areas = areas
            require(np.array_equal(areas, reference_areas), "label areas disagree across runs")
            scores[arm, seed] = run_scores(clean, shifted)
            receipts[d.name] = {"eval_sha256": sha(d / "eval.done.json"),
                                "weights_sha256": rec["weights_sha256"]}
        verify_pair(*pair)
    receipt = args.out / "verification.json"
    require(read(receipt) == dict(inputs_sha256=input_sha, tiles_per_run=N, counts_compared=6 * N * 27,
                                 eval_sha256={k: v["eval_sha256"] for k, v in receipts.items()}),
            "incomplete or mismatched CPU verification")
    result = {"inputs_sha256": input_sha, "N": info["N"], "receipts": receipts,
              "verification_sha256": sha(receipt),
              "decisions": decision(scores, info["N"]),
              "scores": {run_dir(args.out, a, s).name: v for (a, s), v in scores.items()}}
    dst = args.out / ("summary.records.json" if args.records_only else "summary.json")
    if dst.exists():
        require(read(dst) == result, "existing summary differs; refusing overwrite")
    else:
        save_json(dst, result)
    print(json.dumps(result["decisions"], indent=2))
    print("VERIFIED", dst, sha(dst))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("check", "train", "eval", "summary"))
    ap.add_argument("--work", type=Path, default=Path(os.getenv("NRCD_WORK", Path.home() / "nrcd_work")))
    ap.add_argument("--source", type=Path, default=HERE.parents[2], help="locked source root")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ucd", type=Path, help="default WORK/code/UCD")
    ap.add_argument("--config", type=Path, help="default WORK/weights/BIT/config.json")
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--gpu-fraction", type=float, default=0.35, help="process memory cap")
    ap.add_argument("--save-every", type=int, default=5, help="checkpoint every K epochs")
    ap.add_argument("--records-only", action="store_true", help="offline summary from logs and tile counts")
    args = ap.parse_args()
    if (args.command == "train" and not args.arm) or bool(args.arm) != bool(args.seed):
        ap.error("train requires --arm and --seed; eval accepts both or neither")
    if args.arm and args.command not in ("train", "eval"):
        ap.error("check/summary are global")
    if args.records_only and args.command != "summary":
        ap.error("--records-only is for summary")
    if not (0 < args.gpu_fraction <= 1 and 1 <= args.save_every <= EPOCHS):
        ap.error("invalid memory cap or checkpoint interval")
    args.work, args.source, args.out = args.work.resolve(), args.source.resolve(), args.out.resolve()
    args.ucd = (args.ucd or args.work / "code/UCD").resolve()
    args.config = (args.config or args.work / WEIGHTS / "config.json").resolve()
    protected = [args.ucd, args.config.parent, args.source / "analysis_20261211", args.source / "scripts"]
    protected.extend(args.work / k for k in ("j2", "levir_test", "train_levir", "weights"))
    require(args.out not in (args.work, args.source) and
            not any(p.resolve() in (args.out, *args.out.parents) for p in protected),
            "choose an isolated G3 output directory")
    args.inputs = args.out / "inputs.json"
    if args.command == "check":
        check(args)
        return
    if not args.inputs.exists() and args.command == "train":
        check(args)
    info = valid_inputs(args)
    {"train": train, "eval": evaluate, "summary": summary}[args.command](args, info)


if __name__ == "__main__":
    main()
