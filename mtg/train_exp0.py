"""Run the approved ICDAR2015 experiment and evaluate the selected checkpoint once."""

import csv

import hashlib

import json

import math

import os

from pathlib import Path

import random

import time

import cv2

import numpy as np

import torch

from torch.utils.data import DataLoader

from mtg.audit import RESULTS

from mtg.author_dbnetpp import T2P_MECHANISMS, load_author_r18

from inspect import getfile

from mtg.data.dataset import IC15, image_files, read_detection_image, reference_path

from mtg.losses.db_loss import DBLoss

from mtg.models.dbnet import DBNet

from mtg.smoke import evaluate, prepare_eval_tensor, profile

from mtg.utils.common import seed_all, to_device, worker_seed

from mtg.utils.metrics import aggregate

def json_write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)

def checkpoint(path, model, state):
    temporary = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), **state), temporary)
    temporary.replace(path)

def initialize_worker(worker):
    worker_seed(worker)
    cv2.setNumThreads(1)

def warmup_poly_lr(settings, update):
    warmup = settings["warmup_steps"]
    total = settings["max_optimizer_steps"]
    if update < warmup:
        start, end = settings["warmup_start_lr"], settings["lr"]
        return start + (end - start) * update / (warmup - 1)
    progress = (update - warmup + 1) / (total - warmup + 1)
    return settings["lr"] * (1 - progress) ** settings["poly_power"]

@torch.inference_mode()
def score_split(model, paths, labels, inference, deadline=None, annotation_format="icdar2015"):
    model.eval()
    counts = []
    for path in paths:
        if deadline is not None and time.monotonic() >= deadline:
            return None
        reference = reference_path(labels, path, annotation_format)
        _, counts_this_image, _, _ = evaluate(model, path, reference, inference)
        counts.append(counts_this_image)
    return dict(images=len(counts), **aggregate(counts))

def save_training_state(run, model, optimizer, generator, epoch, best, elapsed, stop_reason):
    name, state, pos, gaussian, cached = np.random.get_state()
    checkpoint(run / "resume.pt", model, dict(
        epoch=epoch, optimizer=optimizer.state_dict(), best=best,
        best_payload=torch.load(run / "best.pt", weights_only=True, map_location="cpu") if best else None,
        train_seconds=elapsed, stop_reason=stop_reason, sampler_rng=generator.get_state(),
        python_rng=random.getstate(), numpy_rng=(name, state.tolist(), pos, gaussian, cached),
        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()))

def restore_training_state(run, model, optimizer, loader, generator, deadline):
    snapshot = torch.load(run / "resume.pt", weights_only=True, map_location="cpu")
    epoch = snapshot["epoch"]
    # Replaying input-only epochs restores persistent workers' RNG streams and
    # advances the original sampler without changing the uninterrupted recipe.
    flag = torch.ones((), dtype=torch.bool).share_memory_()
    loader.dataset.replay_flag = flag
    try:
        for index in range(epoch):
            for _ in loader:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Shared deadline reached while restoring the data stream")
            if (index + 1) % 10 == 0:
                print(f"Restored worker augmentation stream through epoch {index + 1}/{epoch}.", flush=True)
    finally:
        flag.zero_()
    assert torch.equal(generator.get_state(), snapshot["sampler_rng"])
    model.load_state_dict(snapshot["model"])
    optimizer.load_state_dict(snapshot["optimizer"])
    random.setstate(snapshot["python_rng"])
    name, values, pos, gaussian, cached = snapshot["numpy_rng"]
    np.random.set_state((name, np.asarray(values, dtype=np.uint32), pos, gaussian, cached))
    torch.set_rng_state(snapshot["torch_rng"])
    torch.cuda.set_rng_state_all(snapshot["cuda_rng"])
    if snapshot["best_payload"] is not None:
        temporary = run / "recovered_best.tmp"
        torch.save(snapshot["best_payload"], temporary)
        temporary.replace(run / "best.pt")
    return epoch, snapshot["best"], snapshot["train_seconds"], snapshot["stop_reason"]

def train(run, cfg, shared_deadline=None, *, resumable=False, step_probe=None, objective=None,
          calibration_steps=None):
    begin = time.monotonic()
    settings = cfg["train"]
    deadline = begin + settings["wall_clock_cap_hours"] * 3600
    if shared_deadline is not None:
        deadline = min(deadline, shared_deadline)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = settings["cublas_workspace_config"]
    seed_all(cfg["seed"])
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    assert torch.cuda.is_available()
    schedule = settings["schedule"]
    if settings["optimizer"] == "SGD":
        assert schedule == "linear_warmup_poly"
        assert 1 < settings["warmup_steps"] < settings["max_optimizer_steps"]
        assert "backbone_lr" not in settings
    else:
        assert settings["optimizer"] == "Adam" and schedule in ("CosineAnnealingLR", "constant")
    assert settings["precision"] == "fp32" and not settings["amp"] and not settings["tf32"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fuse = settings.get("validation_fuse")
    if fuse:
        assert fuse["epoch"] % settings["validate_every_epochs"] == 0

    data = cfg["data"]
    root = Path(data["root"])
    paths = image_files(root / data["train_images"])
    indices = {p.name: i for i, p in enumerate(paths)}
    split_path = RESULTS.parent / "splits" / data["split"]
    if "split_sha256" in data:
        assert hashlib.sha256(split_path.read_bytes()).hexdigest() == data["split_sha256"]
    split = json.loads(split_path.read_text(encoding="utf-8"))
    assert split["seed"] == data.get("split_seed", cfg["seed"])
    assert len(split["train"]) == data["train_images_count"]
    assert len(split["val"]) == data["validation_images_count"]
    assert set(split["train"]).isdisjoint(split["val"])
    assert set(split["train"] + split["val"]) == set(indices)
    val_paths = [paths[indices[name]] for name in split["val"]]
    val_labels = root / data["train_labels"]
    dataset = IC15(data, indices=[indices[name] for name in split["train"]])
    generator = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(dataset, batch_size=settings["batch_size"], shuffle=True,
                        num_workers=settings["workers"], drop_last=settings["drop_last"],
                        generator=generator, worker_init_fn=initialize_worker,
                        pin_memory=True, persistent_workers=settings["workers"] > 0)
    assert len(loader) == settings["batches_per_epoch"]
    assert len(loader) * settings["epochs"] == settings["max_optimizer_steps"]

    project = RESULTS.parent
    model_settings = cfg["model"]
    model_file = Path(__file__).parent / "models" / "dbnet.py"
    assert hashlib.sha256(model_file.read_bytes()).hexdigest() == model_settings["verified_model_source_sha256"]
    strip_gamma = model_settings.get("strip_gamma")
    t2p_alpha = model_settings.get("t2p_alpha")
    if t2p_alpha:
        assert settings["optimizer"] == "SGD" and "backbone_lr" not in settings
        assert not data.get("sass")
        assert hashlib.sha256(model_file.with_name("t2p.py").read_bytes()).hexdigest() == model_settings["t2p_source_sha256"]
        if "t2p_mechanism" in model_settings:
            implementation = Path(getfile(T2P_MECHANISMS[model_settings["t2p_mechanism"]]))
            assert hashlib.sha256(implementation.read_bytes()).hexdigest() == model_settings["t2p_mechanism_sha256"]
    if strip_gamma:
        assert model_settings.get("strip_asf") and not model_settings.get("wfem")
        assert settings["optimizer"] == "SGD" and "backbone_lr" not in settings
        strip_file = model_file.with_name("strip_asf.py")
        assert hashlib.sha256(strip_file.read_bytes()).hexdigest() == model_settings["strip_asf_source_sha256"]
    if "author_checkpoint" in model_settings:
        weight_path = project / model_settings["author_checkpoint"]
        assert hashlib.sha256(weight_path.read_bytes()).hexdigest() == model_settings["author_sha256"]
        model, mapping = load_author_r18(weight_path, wfem=model_settings.get("wfem", False),
                                         strip_asf=model_settings.get("strip_asf", False), t2p=bool(t2p_alpha),
                                         t2p_mechanism=model_settings.get("t2p_mechanism", "multiply"))
        json_write(run / "initialization.json", dict(checkpoint=str(weight_path),
                   sha256=model_settings["author_sha256"],
                   added_wfem_parameters=sum(p.numel() for p in model.wfem.parameters()),
                   added_strip_asf_parameters=sum(p.numel() for p in model.strip_asf.parameters()),
                   added_t2p_parameters=sum(p.numel() for p in model.t2p.parameters()) if t2p_alpha else 0,
                   **mapping))
    else:
        weight_path = project / model_settings["imagenet_checkpoint"]
        assert hashlib.sha256(weight_path.read_bytes()).hexdigest() == model_settings["imagenet_sha256"]
        model_keys = ("backbone", "pretrained", "inner_channels", "k", "use_asf", "asf_init", "dcn")
        model_args = {key: model_settings[key] for key in model_keys}
        for key in ("head_init", "normalize_asf_scores"):
            if key in model_settings:
                model_args[key] = model_settings[key]
        model = DBNet(**model_args)
    model = model.cuda()
    criterion = DBLoss(**cfg["loss"])
    if "probability_bias_init" in cfg["model"]:
        torch.nn.init.constant_(model.probability_head[-2].bias, cfg["model"]["probability_bias_init"])
    parameters = model.parameters()
    gates = {}
    if strip_gamma:
        gamma = model.strip_asf.gamma
        torch.nn.init.constant_(gamma, strip_gamma["initial_value"])
        gates["gamma"] = (gamma, strip_gamma)
    if t2p_alpha:
        alpha = model.t2p.alpha
        torch.nn.init.constant_(alpha, t2p_alpha["initial_value"])
        gates["alpha"] = (alpha, t2p_alpha)
    if gates:
        gate_ids = {id(p) for p, _ in gates.values()}
        parameters = [
            {"params": [p for p in model.parameters() if id(p) not in gate_ids]},
            *({"params": [p], "weight_decay": options["weight_decay"]} for p, options in gates.values()),
        ]
    elif "backbone_lr" in settings:
        backbone = list(model.stem.parameters()) + list(model.stages.parameters())
        backbone_ids = {id(parameter) for parameter in backbone}
        other = [parameter for parameter in model.parameters() if id(parameter) not in backbone_ids]
        parameters = [{"params": other}, {"params": backbone, "lr": settings["backbone_lr"]}]
    if settings["optimizer"] == "SGD":
        optimizer = torch.optim.SGD(parameters, lr=settings["lr"], momentum=settings["momentum"],
                                    weight_decay=settings["weight_decay"])
    else:
        optimizer = torch.optim.Adam(parameters, lr=settings["lr"], weight_decay=settings["weight_decay"])
    if gates:
        gate_groups = {}
        for name, (param, _) in gates.items():
            group, = [g for g in optimizer.param_groups if any(p is param for p in g["params"])]
            assert len(group["params"]) == 1 and group["weight_decay"] == 0.0
            gate_groups[id(group)] = name
        json_write(run / "optimizer_groups.json", {
            **{f"{name}_initial": param.item() for name, (param, _) in gates.items()},
            "groups": [{"lr": group["lr"], "weight_decay": group["weight_decay"],
                        "momentum": group["momentum"], "tensors": len(group["params"]),
                        "parameters": sum(p.numel() for p in group["params"]),
                        "gamma_only": gate_groups.get(id(group)) == "gamma",
                        "gate": gate_groups.get(id(group))} for group in optimizer.param_groups],
        })
    scheduler = None
    if settings["schedule"] == "CosineAnnealingLR":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["epochs"],
                                                               eta_min=settings["eta_min"])
    print(f"Training on {torch.cuda.get_device_name()} with {len(dataset)} train images, "
          f"{len(val_paths)} validation images, and {len(loader)} batches per epoch.", flush=True)
    torch.cuda.reset_peak_memory_stats()

    step = completed = batch_in_epoch = 0
    best = None
    stop_reason = "completed_schedule"
    loss_names = ("total_loss", "bce_loss", "l1_loss", "dice_loss")
    if step_probe is not None and step_probe.teacher is not None:
        loss_names += ("kd_p_mse", "kd_t_mse")
    if objective is not None:
        assert step_probe is None
        loss_names += objective.loss_names
    fields = ["epoch", "completed_batches", "optimizer_updates", *loss_names,
              "lr", "backbone_lr", "train_elapsed_seconds", "peak_allocated_mib",
              "images", "tp", "gt", "pred", "ignored_pred", "precision", "recall", "hmean"]
    fields.extend(f"gamma_{level}" for level in model.wfem)
    if model_settings.get("strip_asf"):
        fields.append("gamma_strip_asf")
    if t2p_alpha:
        fields.append("alpha_t2p")
    history_path = run / "history.csv"
    previous_seconds = 0.0
    if resumable:
        assert schedule == "linear_warmup_poly" and settings["workers"] > 0
        if (run / "resume.pt").exists():
            completed, best, previous_seconds, stop_reason = restore_training_state(
                run, model, optimizer, loader, generator, deadline)
            print(f"Restored epoch {completed} for {run.name}.", flush=True)
            step = completed * len(loader)
            if completed:
                batch_in_epoch = len(loader)
                with history_path.open(newline="", encoding="utf-8") as stream:
                    rows = [row for index, row in enumerate(csv.DictReader(stream)) if index < completed]
                assert [int(row["epoch"]) for row in rows] == list(range(1, completed + 1))
                temporary = history_path.with_suffix(".tmp")
                with temporary.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fields)
                    writer.writeheader()
                    writer.writerows(rows)
                temporary.replace(history_path)
        else:
            save_training_state(run, model, optimizer, generator, 0, None, 0.0, stop_reason)
    halted = stop_reason == "validation_hmean_below_threshold"
    with history_path.open("a" if completed else "w", newline="", encoding="utf-8") as stream:
        history = csv.DictWriter(stream, fields, extrasaction="ignore")
        if not completed:
            history.writeheader()
        for epoch in range(completed + 1, completed + 1 if halted else settings["epochs"] + 1):
            model.train()
            sums = dict.fromkeys(loss_names, 0.0)
            batch_in_epoch = 0
            for image, target in loader:
                if time.monotonic() >= deadline:
                    break
                if step_probe is not None:
                    step_probe.before(step)
                if objective is not None:
                    objective.before(step)
                image = image.cuda(non_blocking=True)
                target = to_device(target, "cuda")
                if schedule == "linear_warmup_poly":
                    lr = warmup_poly_lr(settings, step)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                soft_targets = step_probe.teacher_maps(image) if step_probe is not None else None
                prediction = model(image) if objective is None else objective.student_forward(model, image)
                loss, components = criterion(prediction, target)
                losses = [components["bce"], components["l1"], components["dice"]]
                if objective is not None:
                    loss, terms = objective.loss(loss, prediction, target)
                    losses.extend(terms)
                if soft_targets is not None:
                    p, t = soft_targets
                    assert p.shape == prediction["probability"].shape and t.shape == prediction["threshold"].shape
                    p_mse = torch.nn.functional.mse_loss(prediction["probability"], p)
                    t_mse = torch.nn.functional.mse_loss(prediction["threshold"], t)
                    loss = loss + 5 * p_mse + 10 * t_mse
                    losses.extend((p_mse.detach(), t_mse.detach()))
                values = torch.stack([loss.detach(), *losses]).tolist()
                if not all(map(math.isfinite, values)):
                    raise FloatingPointError(f"Nonfinite loss at epoch={epoch}, step={step + 1}")
                loss.backward()
                optimizer.step()
                if step_probe is not None:
                    step_probe.after(step)
                if objective is not None:
                    objective.after(step)
                step += 1
                batch_in_epoch += 1
                for key, value in zip(loss_names, values):
                    sums[key] += value
                if step == calibration_steps:
                    return {key: value / batch_in_epoch for key, value in sums.items()}
                if step == 1 or step % 25 == 0:
                    print(f"epoch={epoch} batch={batch_in_epoch}/{len(loader)} step={step} "
                          f"loss={values[0]:.5f} lr={optimizer.param_groups[0]['lr']:.8g} "
                          f"mem={torch.cuda.max_memory_allocated()/2**20:.0f}MiB "
                          f"elapsed={time.monotonic()-begin:.1f}s", flush=True)
            optimizer.zero_grad(set_to_none=True)
            if batch_in_epoch < len(loader):
                stop_reason = f"{settings['wall_clock_cap_hours']}_hour_cap"
                break
            completed = epoch
            row = dict(epoch=epoch, completed_batches=step, optimizer_updates=step,
                       **{key: value / batch_in_epoch for key, value in sums.items()},
                       lr=optimizer.param_groups[0]["lr"],
                       train_elapsed_seconds=previous_seconds + time.monotonic() - begin,
                       peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
            if objective is not None:
                objective.record_epoch(epoch, row)
            if "backbone_lr" in settings:
                row["backbone_lr"] = optimizer.param_groups[1]["lr"]
            row.update({f"gamma_{level}": block.gamma.item() for level, block in model.wfem.items()})
            if model_settings.get("strip_asf"):
                row["gamma_strip_asf"] = model.strip_asf.gamma.item()
            if t2p_alpha:
                row["alpha_t2p"] = model.t2p.alpha.item()
            if scheduler is not None:
                scheduler.step()
            if epoch % settings["checkpoint_every_epochs"] == 0:
                checkpoint(run / "last.pt", model, row)
            if epoch % settings["validate_every_epochs"] == 0:
                metrics = score_split(model, val_paths, val_labels, cfg["inference"], deadline,
                                      data.get("annotation_format", "icdar2015"))
                if metrics is not None:
                    row.update(metrics)
                    if best is None or metrics["hmean"] > best["hmean"]:
                        best = row.copy()
                        checkpoint(run / "best.pt", model, best)
                    print(f"validation epoch={epoch} P={metrics['precision']:.5f} "
                          f"R={metrics['recall']:.5f} H={metrics['hmean']:.5f} "
                          f"best_epoch={best['epoch']}"
                          + (f" gamma={row['gamma_strip_asf']:.9g}" if "gamma_strip_asf" in row else "")
                          + (f" alpha={row['alpha_t2p']:.9g}" if t2p_alpha else ""),
                          flush=True)
                    if fuse and epoch == fuse["epoch"] and metrics["hmean"] < fuse["min_hmean"]:
                        stop_reason = "validation_hmean_below_threshold"
                    elif epoch == settings.get("zero_val_hmean_stop_epoch") and metrics["hmean"] == 0.0:
                        stop_reason = "zero_val_hmean_at_epoch_15"
            history.writerow(row)
            stream.flush()
            if resumable and (epoch == 1 or epoch % settings["checkpoint_every_epochs"] == 0):
                save_training_state(run, model, optimizer, generator, epoch, best,
                                    row["train_elapsed_seconds"], stop_reason)
            if stop_reason in ("zero_val_hmean_at_epoch_15", "validation_hmean_below_threshold"):
                print(f"Validation fuse tripped at epoch {epoch}. Final test skipped.", flush=True)
                break
            if time.monotonic() >= deadline and epoch < settings["epochs"]:
                stop_reason = f"{settings['wall_clock_cap_hours']}_hour_cap"
                break

    state = dict(completed_epochs=completed, completed_batches=step, optimizer_updates=step,
                 last_epoch_batches=batch_in_epoch, batches_per_epoch=len(loader),
                 stop_reason=stop_reason, train_seconds=previous_seconds + time.monotonic() - begin)
    checkpoint(run / "last.pt", model, state)
    json_write(run / "train_end.json", state)
    if best is None:
        raise RuntimeError("No complete scheduled validation pass; cannot select a test checkpoint.")
    return model, best, state

