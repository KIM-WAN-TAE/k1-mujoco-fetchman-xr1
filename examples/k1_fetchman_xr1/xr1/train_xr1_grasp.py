"""Fresh K1 arm specialization of the official XR-1 base, with episode-held-out validation."""
import argparse
from contextlib import nullcontext
import os
from bisect import bisect_right
from collections import OrderedDict
from itertools import accumulate
import json
import math
from pathlib import Path
import random
import time

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from safetensors.torch import load_file, save_file
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from mibot.data.collate.custom_collate import CustomCollate
from mibot.models.VLA.XR1 import xr1
from mibot.utils.io import ACTION_EPS, normalize_quantile, resize_image

HORIZON, WIDTH, JOINTS = 30, 60, 23
TASK = "Grasp the carton on the low white cabinet with both hands and lift it clear of the shelf."
BASE_REVISION = "ee21d524b5c52ac961d941e1bc7d6d92836c3d5e"


def atomic_json(path, value):
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


class Grasps(Dataset):
    def __init__(self, root, assignment, group, stats=None):
        info = json.loads((root / "meta/info.json").read_text())
        episodes = sorted(pq.read_table(root / "meta/episodes").to_pylist(), key=lambda e: e["episode_index"])
        self.joints = info["features"]["action"]["names"]
        assert self.joints == info["features"]["observation.state"]["names"] and len(self.joints) == JOINTS
        assert info["fps"] == 25 and set(assignment) == {str(e["episode_index"]) for e in episodes}
        self.arms = np.array([i for i, name in enumerate(self.joints) if any(
            x in name for x in ("shoulder", "elbow", "wrist"))])
        assert len(self.arms) == 10
        self.rows = []
        self.sample_weights = []
        self.readers = OrderedDict()
        self.mask = torch.zeros((HORIZON, WIDTH), dtype=torch.bool)
        self.mask[:, self.arms] = True
        windows, states, target_sum, target_square = [], [], 0, 0
        for e in episodes:
            ep = e["episode_index"]
            if assignment[str(ep)] != group:
                continue
            raw = root / "by_episode" / f"episode_{ep:03d}"
            with np.load(raw / "trajectory.npz") as z:
                a, b, _, _ = z["phase_ticks"]
                time_ticks = z["time"]
                start_s, end_s = time_ticks[[a, b]]
                raw_contact = z["box_palm_contacts_post_step"]
                raw_height = z["qpos"][:, -5]
                shelf_height = raw_height[a]
            data = root / info["data_path"].format(chunk_index=e["data/chunk_index"], file_index=e["data/file_index"])
            table = pq.read_table(data, columns=["timestamp", "observation.state", "action"])
            st, en = np.searchsorted(table["timestamp"].to_numpy(), [start_s-1e-6, end_s-1e-6])
            assert 0 <= st < en <= len(table) == e["length"] and en - st >= HORIZON, (ep, st, en)
            table = table.slice(int(st), int(en-st))
            state = np.stack(table["observation.state"].to_numpy()).astype(np.float32)
            target = np.stack(table["action"].to_numpy()).astype(np.float32)
            assert np.isfinite(state).all() and np.isfinite(target).all()
            path = raw / "head_rgb.mp4"
            with av.open(str(path)) as reader:
                stream = reader.streams.video[0]
                assert stream.frames == e["length"] and stream.average_rate == 25
            count = len(state) - 4
            raw_ticks = np.searchsorted(time_ticks, table["timestamp"].to_numpy()[:count]-1e-6)
            bilateral = raw_contact[raw_ticks] >= 2
            has_lift = raw_height[raw_ticks] > shelf_height + .035
            # Increase exposure to squeeze and lift, where a small error can break the closed-loop task.
            self.sample_weights.extend(np.where(has_lift, 3.0, np.where(bilateral, 1.8, 1.0)).tolist())
            ii = np.minimum(np.arange(count)[:, None] + np.arange(HORIZON), len(target) - 1)
            values = target[ii].astype(np.float64)
            target_sum += values.sum(0)
            target_square += np.square(values).sum(0)
            states.append(state)
            windows.append(count)
            self.rows.append((ep, path, int(st), state, target))
        self.ends = list(accumulate(windows))
        assert self.rows
        if stats is None:
            mean = target_sum / len(self)
            std = np.sqrt(np.maximum(target_square / len(self) - mean**2, 0))
            q01, q99 = np.percentile(np.concatenate(states), (1, 99), axis=0)
            stats = dict(joint_order=self.joints, active_indices=self.arms.tolist(), state_width=WIDTH,
                         mean_per_action_step=mean.tolist(), std_per_action_step=np.maximum(std, .01).tolist(),
                         state_q01=q01.tolist(), state_q99=q99.tolist(), action_representation="raw joint targets in radians")
        self.stats = stats
        self.mean, self.std, self.q01, self.q99 = (np.asarray(stats[k], dtype=np.float32) for k in (
            "mean_per_action_step", "std_per_action_step", "state_q01", "state_q99"))
        assert self.mean.shape == (HORIZON, JOINTS) and np.isfinite(self.mean).all()

    def __len__(self):
        return self.ends[-1]

    def image(self, path, frame):
        if path not in self.readers:
            if len(self.readers) >= 8:
                self.readers.popitem(last=False)[1].close()
            self.readers[path] = av.open(str(path))
            self.readers[path].streams.video[0].thread_count = 1
        self.readers.move_to_end(path)
        reader = self.readers[path]
        stream = reader.streams.video[0]
        pts = (stream.start_time or 0) + round(frame / (25 * stream.time_base))
        reader.seek(pts, stream=stream, backward=True, any_frame=False)
        for decoded in reader.decode(stream):
            if decoded.pts == pts:
                return resize_image(decoded.to_image(), factor=32, max_pixels=160000)
            if decoded.pts > pts:
                break
        raise ValueError(f"Missing 25 Hz frame {frame} in {path}")

    def __getitem__(self, item):
        row = bisect_right(self.ends, item)
        i = item - (self.ends[row-1] if row else 0)
        _, path, start, state_raw, action_raw = self.rows[row]
        image = self.image(path, start+i)
        action = torch.zeros(HORIZON, WIDTH, dtype=torch.float32)
        j = np.minimum(i + np.arange(HORIZON), len(action_raw) - 1)
        action[:, self.arms] = torch.from_numpy(((action_raw[j] - self.mean) / (self.std + ACTION_EPS))[:, self.arms])
        state = torch.zeros(1, WIDTH, dtype=torch.float32)
        state[0, :JOINTS] = torch.from_numpy(normalize_quantile(state_raw[i], self.q01, self.q99))

        return build_item(image, action, state, self.mask)

    def close(self):
        for reader in self.readers.values():
            reader.close()
        self.readers.clear()

    def validation_indices(self):
        # Three fixed times per episode, scored over the actually executed first 5 actions.
        return [lo + round(fraction * (hi-lo-1)) for lo, hi in zip([0, *self.ends[:-1]], self.ends, strict=True)
                for fraction in (.06, .43, .77)]


def build_item(image,action,state,mask):
    def turn(role,text):
        return {"role":role,"content":[{"type":"text","text":text}]}
    obs=[{"role":"user","content":[{"type":"image","image":image},{"type":"text","text":f"\n{TASK} /no_cot"}]},
         turn("assistant","<cot></cot>")]
    return dict(messages=[*obs,turn("user","Robot state: <state>"),
                          turn("assistant","".join(f"<a_{j}>" for j in range(HORIZON))+"<score>")],
                action=action,state=state,action_mask=mask,vlm_action_target=action,
                vlm_action_mask=mask,vlm_action_actual_length=HORIZON)


class OnlineGrasps(Dataset):
    def __init__(self, paths, assignment, reference):
        self.mask=reference.mask
        self.arms,self.mean,self.std,self.q01,self.q99=(getattr(reference,k) for k in
                                                       ("arms","mean","std","q01","q99"))
        self.rows=[]
        for path in paths:
            report=json.loads(path.with_name("report.json").read_text())
            assert report["diagnostic_pass"] and not report["first_fixture_contact"]
            assert any(e["signal"]=="ARM_START" and e["backend"]=="simulation retarget teacher" for e in report["events"])
            assert any(e["signal"]=="GRASP_DONE" for e in report["events"])
            with np.load(path,allow_pickle=False) as data:
                ep=int(data["episode"])
                assert assignment[str(ep)]=="fit" and int(data["fps"])==25
                rgb,state,target=(data[k] for k in ("rgb","state","target"))
            assert rgb.shape[1:]==(240,320,3) and state.shape==target.shape==(len(rgb),JOINTS)
            assert len(rgb)>HORIZON and np.isfinite(state).all() and np.isfinite(target).all()
            self.rows.append((ep,rgb,state,target))
        self.ends=list(accumulate(len(s)-4 for _,_,s,_ in self.rows))
        if len(set(r[0] for r in self.rows))<4 or len(self)<400:
            raise ValueError("At least four fit episodes and 400 achieved frames are needed for handoff adaptation")

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self,item):
        row=bisect_right(self.ends,item)
        i=item-(self.ends[row-1] if row else 0)
        _,rgb,states,targets=self.rows[row]
        image=resize_image(Image.fromarray(rgb[i]).resize((640,480),Image.Resampling.BILINEAR),
                           factor=32,max_pixels=160000)
        action=torch.zeros(HORIZON,WIDTH,dtype=torch.float32)
        j=np.minimum(i+np.arange(HORIZON),len(targets)-1)
        action[:,self.arms]=torch.from_numpy(((targets[j]-self.mean)/(self.std+ACTION_EPS))[:,self.arms])
        state=torch.zeros(1,WIDTH,dtype=torch.float32)
        state[0,:JOINTS]=torch.from_numpy(normalize_quantile(states[i],self.q01,self.q99))
        return build_item(image,action,state,self.mask)


def build(base):
    # Building the frozen 5B prior directly on CUDA avoids a duplicate, temporarily
    # fp32 model in the training container's host-memory budget during restart.
    build_context = torch.device("cuda") if os.environ.get("XR1_BUILD_ON_GPU") == "1" else nullcontext()
    with build_context:
        model = xr1(freq_coefficient=1., freq_excluded_dims=[], ffn_gradient_checkpointing=False,
                    async_train=False, action_dim=WIDTH, state_dim=WIDTH, action_length=HORIZON)
    state = torch.load(base, map_location="cpu", mmap=True, weights_only=True)["module"]
    model.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
    del state
    model.requires_grad_(False)
    # Retain XR-1 perception and motion prior, but initialize the robot-specific output projections anew.
    fresh = [model.action_output_layer.layers[-1], model.action_projector_choice[-1].layers[-1],
             model.score_projector_choice[-1].layers[-1]]
    for block in fresh:
        block.reset_parameters()
    for block in [*list(model.dit.layers[-2:]), model.state_projector, model.state_projector_choice,
                  model.action_projector, model.action_output_layer, *fresh]:
        block.requires_grad_(True)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.training_repeat = 2
    model.train()
    model.vlm.eval()
    return model.cuda()


def cuda_batch(batch):
    return {k: v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


@torch.inference_mode()
def validate(model, examples, collate, dataset):
    model.eval()
    arms = dataset.arms.tolist()
    scale = torch.as_tensor(dataset.std[:, arms] + ACTION_EPS, device="cuda")
    err = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(1701)
        torch.cuda.manual_seed(1701)
        for item in examples:
            inputs = collate.processor.apply_chat_template(item["messages"][:2], tokenize=True, return_dict=True,
                                                           return_tensors="pt", do_resize=False)
            inputs["position_ids"] = collate._position_ids(inputs)
            inputs.update(action=torch.zeros_like(item["action"])[None].bfloat16(),
                          action_mask=item["action_mask"][None], state=item["state"][None])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model.generate(cuda_batch(inputs))[0].float()
            delta = (pred[:, arms] - item["action"][:, arms].cuda()) * scale
            err.append([delta[:5].abs().mean().item(), delta.abs().mean().item()])
    model.train()
    model.vlm.eval()
    next5, horizon = np.mean(err, axis=0)
    return dict(next_5_arm_mae_rad=float(next5), horizon_arm_mae_rad=float(horizon), samples=len(err))


def save_inference(directory, filename, parameters):
    temporary=directory/(filename+".part")
    save_file({k:v.detach().cpu().bfloat16().contiguous() for k,v in parameters.items()},temporary)
    temporary.replace(directory/filename)


def save_resume(directory,step,parameters,optimizer,best):
    def cpu_copy(x):
        if isinstance(x,torch.Tensor):
            return x.detach().cpu()
        if isinstance(x,dict):
            return {k:cpu_copy(value) for k,value in x.items()}
        if isinstance(x,(list,tuple)):
            return type(x)(cpu_copy(value) for value in x)
        return x
    optimizer.zero_grad(set_to_none=True)
    temp=directory/"training.pt.part"
    torch.save(dict(step=step,best=best,model={k:cpu_copy(value) for k,value in parameters.items()},
                    optimizer=cpu_copy(optimizer.state_dict()),cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),python_rng=random.getstate()),temp)
    temp.replace(directory/"training.pt")
    atomic_json(directory/"progress.json",dict(step=step,best=best,checkpoint="training.pt"))


def restore_resume(directory,parameters,optimizer):
    path=directory/"training.pt"
    if not path.is_file():
        return 0,float("inf")
    data=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    if set(data["model"]) != set(parameters):
        raise ValueError("resume tensor schema does not match the task")
    with torch.no_grad():
        for k,value in parameters.items():
            value.copy_(data["model"][k])
    optimizer.load_state_dict(data["optimizer"])
    torch.set_rng_state(data["cpu_rng"])
    torch.cuda.set_rng_state(data["cuda_rng"])
    random.setstate(data["python_rng"])
    return int(data["step"]),float(data["best"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "base", "split", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--eval-every", type=int, default=400)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lift-bias", action="store_true", help="sample squeeze ×1.8 and lift ×3")
    p.add_argument("--online-grasp",type=Path,nargs="+")
    p.add_argument("--init-fresh",type=Path)
    p.add_argument("--online-share",type=float,default=.38)
    p.add_argument("--lr",type=float,default=6e-5)
    p.add_argument("--checkpoint-every",type=int,default=1000)
    p.add_argument("--resume",action="store_true")
    a = p.parse_args()
    if min(a.steps,a.eval_every,a.batch)<=0 or a.checkpoint_every<0 or a.workers<0:
        p.error("invalid training step, checkpoint, or worker settings")
    a.out.mkdir(parents=True, exist_ok=a.resume)
    torch.manual_seed(42)
    random.seed(42)
    torch.set_num_threads(2)
    split = json.loads(a.split.read_text())["split"]
    fit = Grasps(a.dataset, split, "fit")
    val = Grasps(a.dataset, split, "validation", fit.stats)
    online=OnlineGrasps(a.online_grasp,split,fit) if a.online_grasp else None
    if not 0 <= a.online_share < 1 or not 0 < a.lr <= 1e-3 or (a.init_fresh and online is None):
        p.error("invalid handoff adaptation settings")
    configs = dict(architecture="xr1_k1_arm_fresh_v1", base_model="XiaomiRobotics/Xiaomi-Robotics-1-5B",
                   base_revision=BASE_REVISION, initialization="official XR-1 only; new K1 output projections and optimizer",
                   task=TASK, horizon=HORIZON, action_width=WIDTH, active_action_dims=JOINTS, active_indices=fit.arms.tolist(),
                   fit_episodes=[row[0] for row in fit.rows], val_episodes=[row[0] for row in val.rows],
                   heldout_test_episodes=[int(i) for i, group in split.items() if group == "test"],
                   windows=dict(fit=len(fit), validation=len(val)), steps=a.steps, batch=a.batch,
                   sampling="contact and lift weighted" if a.lift_bias else "uniform",
                   lr=a.lr,eval_every=a.eval_every,checkpoint_every=a.checkpoint_every,
                   dataset=str(a.dataset),split=str(a.split))
    if online is not None:
        configs.update(online_windows=len(online),online_trials=len(online.rows),
                       online_episodes=sorted(set(r[0] for r in online.rows)),online_share=a.online_share,
                       online_sources=[str(x) for x in a.online_grasp])
    collate = CustomCollate()
    test = collate([fit[0], fit[len(fit)-1]])
    assert test["action"].shape == (2, HORIZON, WIDTH) and torch.equal(test["action_mask"][0], fit.mask)
    assert not test["action"][~test["action_mask"]].any()
    fit.close()
    print(json.dumps(configs), flush=True)
    print("Loading official pretrained XR-1 on", torch.cuda.get_device_name(), flush=True)
    model = build(a.base)
    parameters = {k: v for k, v in model.named_parameters() if v.requires_grad}
    configs.update(trainable_parameters=sum(v.numel() for v in parameters.values()), trainable_keys=list(parameters))
    if a.init_fresh:
        prev=json.loads((a.init_fresh/"config.json").read_text())
        if prev["base_revision"] != BASE_REVISION or prev["architecture"] != configs["architecture"] or (
                 json.loads((a.init_fresh/"normalization.json").read_text())!=fit.stats):
            raise ValueError("adaptation checkpoint has a different XR-1 base or K1 normalization")
        weights=load_file(a.init_fresh/"model.safetensors")
        if set(weights)!=set(parameters):
            raise ValueError("adaptation checkpoint is not a fresh K1 task policy")
        with torch.no_grad():
            for k,v in weights.items():
                parameters[k].copy_(v)
        configs.update(initialization="continue the new XR-1 K1 policy with successful off-centre teacher demos",
                       parent=str(a.init_fresh),parent_best=json.loads((a.init_fresh/"best.json").read_text()))
    if a.resume and (a.out/"config.json").exists():
        if json.loads((a.out/"config.json").read_text())!=configs or json.loads(
                (a.out/"normalization.json").read_text())!=fit.stats:
            raise ValueError("resume requires the original training arguments and data")
    else:
        atomic_json(a.out / "normalization.json", fit.stats)
        atomic_json(a.out / "config.json", configs)
    optimizer = torch.optim.AdamW(list(parameters.values()), lr=a.lr, fused=True, weight_decay=.01)
    initial,best=restore_resume(a.out,parameters,optimizer) if a.resume else (0,float("inf"))
    if initial and not 0<initial<=a.steps:
        raise ValueError("resume step is outside the configured run")
    if initial:
        print(f"Restored training parameters, optimizer and RNG at step {initial:,}/{a.steps:,}.",flush=True)
    sampler_rng = torch.Generator().manual_seed(42)
    if a.lift_bias:
        sample = torch.multinomial(torch.tensor(fit.sample_weights), a.steps*a.batch, replacement=True,
                                   generator=sampler_rng)
    else:
        sample = torch.randint(len(fit), (a.steps*a.batch,), generator=sampler_rng)
    training=fit
    if online is not None:
        take=torch.rand(len(sample),generator=sampler_rng)<a.online_share
        sample[take]=len(fit)+torch.randint(len(online),(int(take.sum()),),generator=sampler_rng)
        training=ConcatDataset([fit,online])
    loader = DataLoader(training, batch_size=a.batch, sampler=sample[initial*a.batch:].tolist(), num_workers=a.workers,

                        collate_fn=collate, pin_memory=True, multiprocessing_context="spawn" if a.workers else None,
                        generator=torch.Generator().manual_seed(43))
    examples = [val[i] for i in val.validation_indices()]
    val.close()

    def log(values):
        line = json.dumps(values, allow_nan=False)
        print(line, flush=True)
        with (a.out / "metrics.jsonl").open("a") as f:
            f.write(line+"\n")

    if not initial:
        log(dict(step=0, kind="validation", **validate(model, examples, collate, val)))
    else:
        log(dict(step=initial,kind="resume",target_steps=a.steps))
    start = time.monotonic()
    losses_window = []
    for step, batch in enumerate(loader, initial+1):
        optimizer.zero_grad(set_to_none=True)
        lr = a.lr * min(step/100, 1.) * (.22 + .78 * (.5 + .5 * math.cos(math.pi * step/a.steps)))
        optimizer.param_groups[0]["lr"] = lr
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = model(cuda_batch(batch), return_loss=True)
        losses["loss"].backward()
        grad = torch.nn.utils.clip_grad_norm_(list(parameters.values()), 1., error_if_nonfinite=True)
        if step == 1:
            output = model.action_output_layer.layers[-1].weight
            active = fit.arms.tolist()
            before = output[active].detach().clone()
            assert output.grad[active].count_nonzero().item() and not output.grad[~fit.mask[0]].count_nonzero().item()
        optimizer.step()
        if step == 1:
            assert not torch.equal(before, output[active].detach())
            print("Verified GPU update on the ten arm outputs with all other output gradients zero.", flush=True)
        losses_window.append(losses["loss"].detach())
        if step in (1, 2, 3) or step % 50 == 0:
            log(dict(step=step, kind="train", loss=torch.stack(losses_window).mean().item(), lr=lr,
                     grad_norm=grad.item(), elapsed_s=round(time.monotonic()-start, 1)))
            losses_window.clear()
        if step in (100, a.steps) or step % a.eval_every == 0:
            score = validate(model, examples, collate, val)
            log(dict(step=step, kind="validation", **score))
            if score["next_5_arm_mae_rad"] < best:
                best = score["next_5_arm_mae_rad"]
                save_inference(a.out,"model.safetensors",parameters)
                atomic_json(a.out / "best.json", dict(step=step, **score))
        if a.checkpoint_every and (step in (100,a.steps) or step % a.checkpoint_every==0):
            save_resume(a.out,step,parameters,optimizer,best)
            save_inference(a.out,"latest_model.safetensors",parameters)
            atomic_json(a.out/"latest_inference.json",dict(step=step,weights="latest_model.safetensors"))
            print(f"Saved resumable training checkpoint at {step:,}/{a.steps:,}.",flush=True)
        if a.checkpoint_every and step % (10*a.checkpoint_every)==0:
            save_inference(a.out,f"milestone-{step:06d}.safetensors",parameters)
    if a.checkpoint_every:
        save_inference(a.out,"final_model.safetensors",parameters)
    atomic_json(a.out / "complete.json", dict(steps=a.steps, best_next_5_arm_mae_rad=best))
    print(f"Completed {a.steps:,} training steps.",flush=True)


if __name__ == "__main__":
    main()
