python test_model_task_1.py --model-path results/task1_cartpole/LAB5_315554051_task1.pt
python test_model_task_2.py --model-path results/task2_pong_vanilla/LAB5_315554051_task2.pt

# # 移除 PER (保留 DDQN + 3-Step)
# python dqn_task3.py --no-per --wandb-run-name ablation-no-per --save-dir ./results/ablation_no_per

# # 移除 Multi-Step (改為 1-Step，保留 DDQN + PER)
# python dqn_task3.py --n-step 1 --wandb-run-name ablation-1step --save-dir ./results/ablation_1step

# # 移除 DDQN (保留 PER + 3-Step)
# python dqn_task3.py --no-ddqn --wandb-run-name ablation-no-ddqn --save-dir ./results/ablation_no_ddqn

python test_model_task_3.py --model-path results/task3_pong_enhanced/LAB5_315554051_task3_600000.pt

python test_model_task_3.py --model-path results/task3_pong_enhanced/LAB5_315554051_task3_1000000.pt

python test_model_task_3.py --model-path results/task3_pong_enhanced/LAB5_315554051_task3_1500000.pt

python test_model_task_3.py --model-path results/task3_pong_enhanced/LAB5_315554051_task3_2000000.pt

python test_model_task_3.py --model-path results/task3_pong_enhanced/LAB5_315554051_task3_2500000.pt