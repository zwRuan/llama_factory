import json
from datasets import load_dataset
from tqdm import tqdm

def convert_to_llama_factory_format(dataset):
    formatted_data = []
    for entry in tqdm(dataset, desc="Converting"):
        problem = entry.get("problem", "").strip()
        solution = entry.get("solution", "").strip()

        if not problem or not solution:
            continue  # 跳过不完整的数据

        formatted_entry = {
            "instruction": problem,
            "input": "",   # 保持为空
            "output": solution  # 已经包含推理链 (CoT) + 答案
        }
        formatted_data.append(formatted_entry)

    return formatted_data

def save_to_json(formatted_data, output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(formatted_data, f, indent=4, ensure_ascii=False)

if __name__ == "__main__":
    # 你可以换成 "extended" 或 "all"
    dataset = load_dataset("/volume/pt-train/users/wzhang/ghchen/rzw/DATA/OpenR1-Math-220k", "default")

    # 只取 train split
    train_data = dataset["train"]

    # 转换格式
    formatted_dataset = convert_to_llama_factory_format(train_data)

    # 保存结果
    output_file = "/volume/pt-train/users/wzhang/ghchen/rzw/CODE/LLaMA-Factory/data/openr1_math_220k_llamafactory.json"
    save_to_json(formatted_dataset, output_file)

    print(f"✅ Converted dataset saved to {output_file}, total {len(formatted_dataset)} samples")
