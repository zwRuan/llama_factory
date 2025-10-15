import json
from datasets import load_dataset
from tqdm import tqdm

def convert_to_llama_factory_format(dataset):
    formatted_data = []
    for entry in tqdm(dataset, desc="Converting"):
        question = entry.get("question", "").strip()
        final_answer = entry.get("final_answer", "").strip()
        r1_solution = entry.get("r1_solution_1", "").strip()

        if not question or (not final_answer and not r1_solution):
            continue  # 跳过空数据


        formatted_entry = {
            "instruction": question,
            "input": "",
            "output": r1_solution
        }
        formatted_data.append(formatted_entry)
    return formatted_data

def save_to_json(formatted_data, output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(formatted_data, f, indent=4, ensure_ascii=False)

if __name__ == "__main__":
    # 加载 DeepMath-103K
    dataset = load_dataset("/volume/pt-train/users/wzhang/ghchen/rzw/DATA/DeepMath-103K", "default")

    train_data = dataset["train"]

    # 转换
    formatted_dataset = convert_to_llama_factory_format(train_data)

    # 保存
    output_file = "deepmath_103k_llamafactory.json"
    save_to_json(formatted_dataset, output_file)

    print(f"✅ Converted dataset saved to {output_file}, total {len(formatted_dataset)} samples")
