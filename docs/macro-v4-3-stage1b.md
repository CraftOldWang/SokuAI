# Macro V4.3 Stage 1b

- `wastedSpell` uses full card cost scaling on a whiff and 65% on a full block with zero HP damage and no guard crush. Actions 690–699 are reserved for skill and system cards by the engine.
- `--opp-char-dropout` masks `env[71:91]` for a seeded training episode. It defaults to zero, preserves other observations, and can override the saved value on PPO resume.
- The sparring defender checks gaps after a melee block, can dash through slower bullets, and can use grounded Youmu 623C. The port dispatches the standing 6B input to 401, so the check covers 400, 401, and 404. Card activation uses bit 512, actual hand cost, Youmu skill 101, and spells with early defensive frames (for example, Iku 207).

## Reproduce the BC reference

From the repository root:

```text
node ml/export-iku-bc-reference.mjs
python ml/train_bc_macro.py --data output/ml-data/youmu-top10-high1500-macro-v4 --extra-data output/ml-data/youmu-iku-high100-macro-v4 --extra-repeat 4 --init-ckpt output/ml-models/youmu_bc_top10_high1500_v4.pt --out-tag youmu_bc_top11_high1600_v4_ref --epochs 5 --device cuda --gpu-mem-fraction 0.55 --lr 5e-4 --batch-size 32 --torch-threads 2 --wait-weight 0.3 --class-weight-pow 0.25 --min-val-top1 0.725
```

The export audits all 14 benchmark sets and checks replay IDs and SHA-256 digests against Top 10. Eight Iku replays have set IDs shared with Top 10, but their IDs and digests are distinct. The BC trainer keeps the original Top 10 validation groups. It excludes those groups from extra training and chooses Iku validation groups absent from Top 10. Only Iku training windows are repeated.

Use `node ml/export-iku-bc-reference.mjs --audit-only` to rerun the source audit without exporting. The trainer writes validation results, peak CUDA allocator figures, and JS parity to `output/ml-models/youmu_bc_top11_high1600_v4_ref_metrics.json`.
