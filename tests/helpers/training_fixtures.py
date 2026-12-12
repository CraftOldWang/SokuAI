import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from macro_model_utils import model_dimensions
from train_bc_macro import DELAYS, ROOT, MacroGRU, macro_json_metadata


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seed_actor(folder, version=2, generic=False):
    folder = Path(folder)
    path = folder / f"seed-{version}-{'generic' if generic else 'youmu'}.pt"
    if path.exists():
        return path
    own, env = {2: (77, 91), 3: (100, 102), 4: (138, 190)}[version]
    schema = f"{'generic' if generic else 'youmu-allchar'}-macro-v{version}"
    meta = dict(
        arch="gru_macro",
        feature_version=version,
        hidden_dim=32,
        self_dim=own,
        env_dim=env,
        delay=0,
        mask_prev_input=False,
        macro_schema=schema,
        opp_act_layout="fixed-1024-unk0",
        delay_buckets=DELAYS,
        self_vocab={0: 1, 7: 2},
        opp_vocab={i: i + 1 for i in range(1024)},
        self_mean=np.zeros(own),
        env_mean=np.zeros(env),
        self_std=np.ones(own),
        env_std=np.ones(env),
    )
    if generic:
        meta.update(char_id=2, macro_mode="generic")
    if version == 4:
        meta.update(
            card_vocab_size=257,
            hand_slots=5,
            card_embed_dim=8,
            myon_delivery_gate=True,
            use_action_mask=True,
            macro_count=55,
            hold_cadence=4,
            actionable_decisions=True,
        )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(573)
        model = MacroGRU(*model_dimensions(meta), feature_version=version, macro_schema=schema)
    weights = model.state_dict()
    torch.save({**meta, "model_state": weights}, path)
    model = macro_json_metadata(meta, "unit-test")
    model["weights"] = {key: tensor.tolist() for key, tensor in weights.items()}
    path.with_suffix(".json").write_text(json.dumps(model), encoding="utf8")
    return path


def showcase_manifest(folder):
    files = sorted((ROOT / "showcases").glob("*sakuya*.rep"))[:4]
    assert len(files) == 4
    script = """
      import {readFileSync} from 'node:fs';
      import {createHash} from 'node:crypto';
      import {parseReplayBinary} from './ml/replay-io.mjs';
      const replays = process.argv.slice(1).map((file, i) => {
        const bytes = readFileSync(file), replay = parseReplayBinary(bytes);
        return {file, id: 'showcase-' + i, set: i, ratings: [2400,2400],
          bytes: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex'),
          characters: [replay.player1.character.id,replay.player2.character.id],
          verified: {ok:true,frameCount:replay.frameCount}};
      });
      console.log(JSON.stringify({heldOutOverlap:0,replays}));
    """
    path = folder / "showcase-manifest.json"
    path.write_bytes(
        subprocess.check_output(["node", "--input-type=module", "-e", script, *files], cwd=ROOT)
    )
    return path


def verified_pool_proof(pool, folder):
    digest = checksum(pool)
    assert digest == "d2c768b7d304fed99343534aab37c6ee508da54d4af39d39074af50b062f9113"
    anchors = []
    for row in json.loads(pool.read_bytes())["snapshots"]:
        key = [
            row["replay"],
            str(row["set"]),
            row["side"],
            row["round"],
            row["frame"],
            row["opponent"],
        ]
        anchors.append([json.dumps(key, separators=(",", ":")), row["sha256"]])
    path = folder / "training-proof.json"
    path.write_text(json.dumps([dict(sha256=digest, heldOutOverlap=0, anchors=anchors)]))
    return path


def okizeme_pool(folder):
    path = folder / "okizeme.json"
    subprocess.run(
        [
            "node",
            "analysis/pressure/extract-okizeme-snapshots.mjs",
            "--verified-manifest",
            showcase_manifest(folder),
            "--out",
            path,
            "--limit",
            "1",
        ],
        check=True,
        cwd=ROOT,
        timeout=60,
    )
    return path


def specialist_pools(folder):
    script = """
      import {workerSnapshots} from './tests/helpers/worker-snapshots.mjs';
      const {dir} = await workerSnapshots({after() {}});
      console.log(dir);
    """
    location = subprocess.check_output(
        ["node", "--input-type=module", "-e", script],
        cwd=ROOT,
        text=True,
        encoding="utf8",
        env={**os.environ, **{key: str(folder) for key in ("TMP", "TEMP", "TMPDIR")}},
    ).strip()
    directory = Path(location).resolve()
    assert directory.parent == folder.resolve()
    hook = ROOT / "tests/helpers/worker-partition.mjs"
    return directory, {
        "NODE_OPTIONS": f"{os.environ.get('NODE_OPTIONS', '')} --import={hook.as_uri()}".strip(),
        "TH123_TEST_PARTITION": str(directory),
    }
