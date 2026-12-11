# 链路 3 旧版逐帧 GRU 的导出校验：用验证回合对照 PyTorch 检查点和 JS 模型。
# 分别比较方向、按键输出和隐藏状态的最大绝对误差。
"""Compare a deployed V2 frame GRU with its PyTorch checkpoint on validation rounds."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from train_bc import map_actions
from train_bc_gru import YoumuGRUNet, model_dimensions

ROOT = Path(__file__).resolve().parents[1]
JS = """
import {readFileSync} from 'node:fs';
import {loadModel} from './ml/policy-runtime.mjs';
const model = await loadModel(process.argv[1]);
const sequences = JSON.parse(readFileSync(0,'utf8'));
console.log(JSON.stringify(sequences.map(rows => {
  let h = new Float32Array(model.hiddenDim);
  return rows.map(([own, env, selfAct, oppAct]) => {
    const out = model.forward(own, env, selfAct, oppAct, h);
    h = out.hNext;
    return [...out.dirLogits, ...out.btnLogits, ...h];
  });
})));
"""


@torch.inference_mode()
def verify(data, path):
    ckpt = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=False)
    meta = json.loads((data / "meta.json").read_bytes())
    split_path = data / "split.json"
    if split_path.is_file():
        groups = json.loads(split_path.read_bytes())["validationSets"]
    else:
        groups = json.loads(path.with_name(path.stem + "_metrics.json").read_bytes())["valGroups"]
    deployed = json.loads(path.read_bytes())
    assert (
        deployed["maskPrevInput"]
        and deployed["delay"] == 0
        and deployed["charId"] == meta["charId"]
    )
    model = YoumuGRUNet(*model_dimensions(ckpt)).eval()
    model.load_state_dict(ckpt["model_state"])
    arrays = [
        np.memmap(data / name, dtype=dtype, mode="r").reshape(-1, width)
        for name, dtype, width in [
            ("self.f32", "<f4", 61),
            ("env.f32", "<f4", 71),
            ("acts.i16", "<i2", 2),
        ]
    ]
    rounds = [ep for ep in meta["episodes"] if ep["group"] in groups and ep["length"] >= 64]
    if not rounds:
        raise ValueError("No validation round with 64 consecutive frames")
    chosen = [rounds[i] for i in np.linspace(0, len(rounds) - 1, min(4, len(rounds)), dtype=int)]
    expected, sequences = [], []
    for ep in chosen:
        start = ep["start"] + (ep["length"] - 64) // 2
        own, env, acts = [x[start : start + 64] for x in arrays]
        sequences.append(
            [[s.tolist(), e.tolist(), int(a), int(b)] for s, e, (a, b) in zip(own, env, acts)]
        )
        x = [
            (own - ckpt["self_mean"]) / ckpt["self_std"],
            (env - ckpt["env_mean"]) / ckpt["env_std"],
            map_actions(acts[:, 0], ckpt["self_vocab"]),
            map_actions(acts[:, 1], ckpt["opp_vocab"]),
        ]
        tensors = [torch.from_numpy(a).unsqueeze(0) for a in x]
        hidden = None
        steps = []
        for i in range(64):
            direction, buttons, hidden = model(*(v[:, i : i + 1] for v in tensors), h=hidden)
            steps.append(torch.cat([t.flatten() for t in (direction, buttons, hidden)]).numpy())
        expected.append(steps)
    js = subprocess.run(
        ["node", "--input-type=module", "-e", JS, str(path.resolve())],
        cwd=ROOT,
        input=json.dumps(sequences),
        text=True,
        capture_output=True,
        check=True,
    )
    errors = np.abs(np.asarray(expected) - json.loads(js.stdout))
    result = {
        "steps": len(chosen) * 64,
        "direction": errors[:, :, :9].max().item(),
        "buttons": errors[:, :, 9:15].max().item(),
        "hidden": errors[:, :, 15:].max().item(),
    }
    if not np.isfinite(errors).all() or errors.max() > 1e-5:
        raise ValueError(f"Parity failed: {result}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(verify(args.data, args.model)))
