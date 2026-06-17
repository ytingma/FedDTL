#!/bin/bash

# feature shift in few-shot regime
python main_domain_final.py --dataname DomainNet --IID IID --num_users_per_domain 3 --data_num few-shot --shot_num 16 --seed 2025 --num_users 6
# feature shift with label skew in full-data regime
python main_domain_final.py --dataname DomainNet --IID Dirichlet_domain --alpha 0.1 --data_num all-shot --num_users_per_domain 3 --seed 2025

# b2n class generalization: IID setting in few-shot regime
python main_final.py --dataname Food101 --IID IID --data_num few-shot --shot_num 16 --seed 2025
# b2n class generalization: Non-IID setting in few-shot regime
python main_final.py --dataname Food101 --IID Non-IID --data_num few-shot --shot_num 16 --seed 2025
# b2n class generalization: Dirichlet(0.1) setting in full-data regime
python main_final.py --dataname Food101 --IID Dirichlet --alpha 0.1 --data_num all-shot --seed 2025

echo "Successfully Finished"