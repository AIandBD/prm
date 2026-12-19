import os
import glob
import json
import matplotlib.pyplot as plt
from collections import defaultdict

dataset_name = os.environ.get('PRM_BENCHMARK', 'math500')
model_file = os.environ.get('PRM_GENERATOR', 'Llama-3.2-3B-Instruct')
model_names = [
    'Llama_PRM800K',
    'Llama3.1-8B-PRM-Deepseek-Data',
    'llemma_7b_oprm_prm800k',
    'llemma_7b_prm_metamath',
    'llemma_7b_prm_prm800k',
    'math-psa',
    'math-shepherd-mistral-7b-prm',
    'PURE_PRM_7B',
    'Qwen2.5-Math-7B-PRM800K',
    'Qwen2.5-Math-PRM-7B',
    'Llama3.1-8B-PRM-Mistral-Data',
    'Skywork-o1-Open-PRM-Qwen-2.5-7B',
    'Skywork-o1-Open-PRM-Qwen-2.5-1.5B',
]  

def process_model(model_name):
    
    file_paths = glob.glob(f'{model_file}/{dataset_name}/{model_name}/best_of_n_completions*.jsonl')

    correct_weighted = defaultdict(int)
    correct_maj = defaultdict(int)
    correct_naive = defaultdict(int)
    total_counts = 0

    def process_file(file_path):
        nonlocal total_counts
        with open(file_path, 'r') as file:
            for line in file:
                data = json.loads(line)
                # for k in [2, 4, 8, 16, 32, 64, 128, 256]:
                #     if data[f'pred_weighted@{k}'].strip('\\boxed{()}') in "".join(data['answer'].split()):
                #         correct_weighted[k] += 1
                #     if data[f'pred_maj@{k}'].strip('\\boxed{()}') in "".join(data['answer'].split()):
                #         correct_maj[k] += 1
                #     if data[f'pred_naive@{k}'].strip('\\boxed{()}') in "".join(data['answer'].split()):
                #         correct_naive[k] += 1

                for k in [2, 4, 8, 16, 32, 64, 128, 256]:
                    true_answer = data['answer'].split('####')[-1].strip()
                    
                    if data[f'pred_weighted@{k}'].strip('\\boxed{()}') in true_answer:
                        correct_weighted[k] += 1
                    if data[f'pred_maj@{k}'].strip('\\boxed{()}') in true_answer:
                        correct_maj[k] += 1
                    if data[f'pred_naive@{k}'].strip('\\boxed{()}') in true_answer:
                        correct_naive[k] += 1
                total_counts += 1

    
    for file_path in file_paths:
        process_file(file_path)

    
    at_values = [2, 4, 8, 16, 32, 64, 128, 256]
    accuracy_weighted = [round(correct_weighted[at_val] / total_counts, 3) for at_val in at_values]
    accuracy_maj = [round(correct_maj[at_val] / total_counts, 3) for at_val in at_values]
    accuracy_naive = [round(correct_naive[at_val] / total_counts, 3) for at_val in at_values]

    print(f'Model: {model_name}')
    print(f'accuracy_weighted = {accuracy_weighted}')
    print(f'accuracy_maj = {accuracy_maj}')
    print(f'accuracy_naive = {accuracy_naive}')
    print(f'Total counts: {total_counts}')

    
    accuracy_data = {
        "accuracy_weighted": accuracy_weighted,
        "accuracy_maj": accuracy_maj,
        "accuracy_naive": accuracy_naive
    }

    
    output_file_path = f'{model_file}/{dataset_name}/{model_name}/accuracy_results.json'
    with open(output_file_path, 'w') as f:
        json.dump(accuracy_data, f, indent=4)

    print(f"Accuracy results saved to {output_file_path}")
    print('-' * 50)


for model_name in model_names:
    process_model(model_name)