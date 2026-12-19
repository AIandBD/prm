import os
import json
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os



dataset_name = os.environ.get('PRM_BENCHMARK', 'math500')
model_file = os.environ.get('PRM_GENERATOR', 'Llama-3.2-3B-Instruct')

at_values = [2, 4, 8, 16, 32, 64, 128, 256]



output_dir = f'{model_file}/plots/{dataset_name}'
os.makedirs(output_dir, exist_ok=True)  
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
json_files = []

for model_name in model_names:
    json_path = f'{model_file}/{dataset_name}/{model_name}/accuracy_results.json'
    json_files.append(json_path)


# models = [
#     # 'Llama_PRM800K',
#     'Llama3.1-8B-PRM-Deepseek-Data',
#     'llemma_7b_oprm_prm800k',
#     'llemma_7b_prm_metamath',
#     'llemma_7b_prm_prm800k',
#     'math-psa',
#     'math-shepherd-mistral-7b-prm',
#     'PURE_PRM_7B',
#     # 'Qwen2.5-Math-7B-PRM800K'
#     'Qwen2.5-Math-PRM-7B',
#     'Llama3.1-8B-PRM-Mistral-Data',
#     'Skywork-o1-Open-PRM-Qwen-2.5-7B',
#     'Skywork-o1-Open-PRM-Qwen-2.5-1.5B',
# ]



colors = [
    (0.2, 0.4, 0.6),  
    (0.8, 0.1, 0.1),  
    (0.1, 0.8, 0.1),  
    (0.9, 0.5, 0.0),  
    (0.5, 0.0, 0.5),  
    (0.0, 0.6, 0.8),  
    (0.8, 0.8, 0.0),  
    (0.3, 0.3, 0.3),  
    (0.7, 0.2, 0.5),  
    (0.4, 0.7, 0.9),  
    (0.6, 0.2, 0.8),  
    (0.9, 0.6, 0.7),  
    (0.2, 0.8, 0.7),  
    
    
]
linestyles = ['-', '--', ':']  
methods = ['Best-of-N(weighted)', 'Majority', 'Best-of-N(vanilla)']  


accuracy_data = []
for file in json_files:
    with open(file, 'r') as f:
        data = json.load(f)
        accuracy_data.append(data)


for i, model in enumerate(model_names):
    plt.figure(figsize=(10, 6))
    plt.xscale('log', base=2)  
    plt.xlabel('Number of generations per problem')
    plt.ylabel('Accuracy')
    plt.title(f'{model} - Comparison of Different Methods at {dataset_name}')
    plt.grid(False)  

    
    plt.plot(at_values, accuracy_data[i]['accuracy_weighted'], linestyle=linestyles[0], color=colors[i], label=f'{methods[0]}')
    
    plt.plot(at_values, accuracy_data[i]['accuracy_maj'], linestyle=linestyles[1], color=colors[i], label=f'{methods[1]}')
    
    plt.plot(at_values, accuracy_data[i]['accuracy_naive'], linestyle=linestyles[2], color=colors[i], label=f'{methods[2]}')

    
    plt.legend(loc='upper left', bbox_to_anchor=(0.02, 0.98), fontsize='small', framealpha=0.9)

    
    plt.tight_layout()

    
    output_file = os.path.join(output_dir, f'{model}_methods_comparison.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()  


for j, method in enumerate(methods):
    plt.figure(figsize=(10, 6))
    plt.xscale('log', base=2)  
    plt.xlabel('Number of generations per problem')
    plt.ylabel('Accuracy')
    plt.title(f'{method} - Comparison of Different Models at {dataset_name}')
    plt.grid(False)  

    for i, model in enumerate(model_names):
        if method == 'Best-of-N(weighted)':
            plt.plot(at_values, accuracy_data[i]['accuracy_weighted'], linestyle=linestyles[0], color=colors[i], label=f'{model}')
        elif method == 'Majority':
            plt.plot(at_values, accuracy_data[i]['accuracy_maj'], linestyle=linestyles[1], color=colors[i], label=f'{model}')
        elif method == 'Best-of-N(vanilla)':
            plt.plot(at_values, accuracy_data[i]['accuracy_naive'], linestyle=linestyles[2], color=colors[i], label=f'{model}')

    
    plt.legend(loc='upper left', bbox_to_anchor=(0.02, 0.98), fontsize='x-small', framealpha=0.9)

    
    plt.tight_layout()

    
    output_file = os.path.join(output_dir, f'{method}_models_comparison.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()  

print(f"All plots have been saved to {output_dir}")