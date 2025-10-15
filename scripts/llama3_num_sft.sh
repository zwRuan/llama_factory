LOG_PATH="Logs"
TIME_STAMP=$(date "+%Y-%m-%d_%H-%M-%S")

LOG_NAME="llama3/numinamath_cot/sft"
LOG_PATH="$LOG_PATH/$LOG_NAME/$TIME_STAMP"

export TS_VISIBLE_DEVICES=0,1,2,3
ts -K
ts -S 4

mkdir -p $LOG_PATH
ts --set_logdir $LOG_PATH



ts -G 4 -L llama3_lora_MetaMathQA -O llama3_lora_MetaMathQA.log llamafactory-cli train examples/train/llama3_lora_MetaMathQA.yaml
ts -G 4 -L llama3_fft_MetaMathQA -O llama3_fft_MetaMathQA.log llamafactory-cli train examples/train/llama3_fft_MetaMathQA.yaml