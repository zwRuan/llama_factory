# 在当前目录创建一个叫 uv_llamafactory 的虚拟环境
uv venv uv_llamafactory --python 3.10

# 激活虚拟环境
source uv_llamafactory/bin/activate
cd src/LLaMA-Factory

uv pip install vllm==0.8.3
uv pip install transformers==4.51.0
uv pip install -e ".[metrics]"
uv pip install deepspeed==0.16.9
