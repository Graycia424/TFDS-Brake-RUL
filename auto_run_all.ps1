param([ValidateRange(1, 2147483647)][int]$TrainDraws)

$drawOptions = @()
if ($PSBoundParameters.ContainsKey('TrainDraws')) {
    $drawOptions = @('--train-draws', $TrainDraws)
}

$modelAblation = Join-Path $PSScriptRoot 'experiments/run_vit_ablation.py'
$dataAblation = Join-Path $PSScriptRoot 'experiments/run_data_ablation.py'

function Invoke-Ablation {
    python @args
    if ($LASTEXITCODE -ne 0) {
        throw "消融实验失败，退出码 $LASTEXITCODE。"
    }
}

Write-Host "================ 开始自动运行所有模型消融实验 ================"
# 共享参照组：Sigmoid 回归头、Smooth L1 损失、默认冻结策略。
Invoke-Ablation $modelAblation
# 实验5 (回归头)
Invoke-Ablation $modelAblation --head linear
Invoke-Ablation $modelAblation --head relu
# 实验6 (损失函数)
Invoke-Ablation $modelAblation --loss mse
Invoke-Ablation $modelAblation --loss mae
Invoke-Ablation $modelAblation --loss huber
# 实验7 (冻结策略)
Invoke-Ablation $modelAblation --freeze full_finetune
Invoke-Ablation $modelAblation --freeze shallow_freeze

Write-Host "================ 开始自动运行所有数据消融实验 ================"
# 实验3 (数据来源策略)
Invoke-Ablation $dataAblation @drawOptions --strategy geometry_only --ratio 0.0
Invoke-Ablation $dataAblation @drawOptions --strategy ledger_only --ratio 0.0
# 实验4 (困难样本占比)
Invoke-Ablation $dataAblation @drawOptions --strategy fusion --ratio 0.0
Invoke-Ablation $dataAblation @drawOptions --strategy fusion --ratio 0.4
Invoke-Ablation $dataAblation @drawOptions --strategy fusion --ratio 0.6
Invoke-Ablation $dataAblation @drawOptions --strategy fusion --ratio 0.8
Invoke-Ablation $dataAblation @drawOptions --strategy fusion --ratio 1.0

Write-Host "================ 所有消融实验运行完毕！================"
Write-Host "模型消融结果：logs/ablation_vit_grouped"
Write-Host "标签消融结果：logs/ablation_data"
