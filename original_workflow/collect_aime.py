import json

# Define your model and dataset files
model_files = ['Llama-3.2-1B-Instruct', 'Llama-3.2-3B-Instruct', 'QwQ-32B-AWQ']  # Add more model files if needed
dataset_files = ['aime2023', 'aime2024', 'aime2025']  # Add more dataset files if needed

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

# This will store all results
all_results = {}

def get_result(model_name, model_file, dataset_file):
    file_path = f"{model_file}/{dataset_file}/{model_name}/accuracy_results.json"
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
            return data
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return None
    except Exception as e:
        print(f"Error reading {file_path}: {str(e)}")
        return None

# Loop through all combinations
for model_file in model_files:
    for dataset_file in dataset_files:
        for model_name in model_names:
            result = get_result(model_name, model_file, dataset_file)
            if result is not None:
                # Create a unique key for each combination
                key = f"{model_file}/{dataset_file}/{model_name}"
                all_results[key] = result

# Save all results to a single file
output_file = 'aime_results.json'
with open(output_file, 'w') as f:
    json.dump(all_results, f, indent=4)

print(f"All results have been saved to {output_file}")