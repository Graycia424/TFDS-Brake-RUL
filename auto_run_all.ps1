Write-Host "================ 开始自动运行所有模型消融实验 ================"
# 实验5 (回归头)
python run_vit_ablation.py --head linear
python run_vit_ablation.py --head relu
# 实验6 (损失函数)
python run_vit_ablation.py --loss mse
python run_vit_ablation.py --loss mae
python run_vit_ablation.py --loss huber
# 实验7 (冻结策略)
python run_vit_ablation.py --freeze full_finetune
python run_vit_ablation.py --freeze shallow_freeze

Write-Host "================ 开始自动运行所有数据消融实验 ================"
# 实验3 (数据来源策略)
python run_data_ablation.py --strategy geometry_only --ratio 0.0
python run_data_ablation.py --strategy ledger_only --ratio 0.0
# 实验4 (困难样本占比)
python run_data_ablation.py --strategy fusion --ratio 0.0
python run_data_ablation.py --strategy fusion --ratio 0.4
python run_data_ablation.py --strategy fusion --ratio 0.6
python run_data_ablation.py --strategy fusion --ratio 0.8
python run_data_ablation.py --strategy fusion --ratio 1.0

Write-Host "================ 所有消融实验运行完毕！================"
Write-Host "现在你可以打开 logs/ablation_vit_summary.csv 和 logs/ablation_data_summary.csv"
Write-Host "把里面的真实数据直接填到画图的 python 代码里了！"
