$ErrorActionPreference = 'Stop'
$models = 'output/ml-models'
$source = @('youmu_ppo_macro_v4_1_resume.pt','youmu_ppo_macro_v4_1.pt','youmu_ppo_macro_v4_1_final.pt')
$rivals = @('sakuya_ppo_macro_v1_final.json','remilia_ppo_macro_v1_best.json','remilia_ppo_macro_v1_final.json','yuyuko_ppo_macro_v1.json','reimu_ppo_macro_v1_final.json','iku_bc_macro_v1.json','iku_ppo_macro_v1_final.json') | ForEach-Object { "$models/$_" }
$anchors = @("$models/youmu_ppo_macro_v1_final.json","$models/youmu_ppo_macro_v3_allround1_final.json")
$pools = @('output/analysis/pressure-train-snapshots-top10.json','output/analysis/combo-train-snapshots-v4-top10.json','output/analysis/specialist-train-snapshots-top10.json')
foreach ($file in ($rivals + $anchors + $pools)) {
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing $file" }
}
$parityData = 'output/ml-data/youmu-top10-high1500-macro-v4'
if (!(Test-Path -LiteralPath $parityData -PathType Container)) { throw "Missing $parityData" }
$stem = "$models/youmu_ppo_macro_v4_2"
if (Get-ChildItem -Path "$stem*") { throw 'Existing V4_2 outputs need inspection' }
$hashes = foreach ($file in $source) { Get-FileHash -Algorithm SHA256 -LiteralPath "$models/$file" | Select-Object Path, Hash }
$hashes | ConvertTo-Json | Set-Content -Encoding utf8 "${stem}_v4_1_sha256_before.json"
$hashes | Format-Table -AutoSize
"Checked $($rivals.Count) rival models and $($anchors.Count) anchor models"
$trainArgs = @(
    'ml/train_ppo_macro.py','--resume-ckpt',"$models/$($source[0])",'--out-tag','ppo_macro_v4_2','--updates','240','--checkpoint-interval','20',
    '--device','cuda','--gpu-mem-fraction','0.40','--torch-threads','1','--process-priority','below_normal','--workers','3','--envs-per-worker','3','--rollout-sleep-ms','6','--minibatch-sleep-ms','25','--update-sleep','2.0',
    '--opp-chars','0,2,3,5,6,7,9,13,14,17,18','--lua-prob','0.45','--human-opp-prob','0.32','--human-opp-models'
) + $rivals + @('--anchor-models') + $anchors + @(
    '--block-bonus','0.0','--graze-bonus','0.015','--wasted-spell-penalty','1.2','--guard-crush-bonus','1.8','--spirit-dmg-coef','0.003','--counter-hit-bonus','0.9','--escape-catch-bonus','1.2','--counter-taken-penalty','0.12','--self-crush-penalty','2.0','--low-spirit-flight-penalty','0.012',
    '--sparring-ratio','0.16','--snapshot-pool',$pools[0],'--snapshot-ratio','0.14','--snapshot-horizon','180',
    '--combo-pool',$pools[1],'--combo-ratio','0.20','--combo-horizon','200','--limit100-bonus','2.5','--combo-drop-penalty','0.6',
    '--specialist-pool',$pools[2],'--specialist-ratio','0.16','--specialist-horizon','150','--tech-catch-bonus','1.5','--punish-bonus','1.0',
    '--verify-parity','--parity-data',$parityData
)
$trainer = Start-Process -FilePath (Get-Command python).Source -ArgumentList $trainArgs -WorkingDirectory (Get-Location).Path -WindowStyle Hidden -RedirectStandardOutput "$stem.log" -RedirectStandardError "${stem}_stderr.log" -PassThru
$trainer.Id | Set-Content "${stem}_pid.txt"
"Trainer PID $($trainer.Id)"
