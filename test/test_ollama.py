import torch
import clip
from PIL import Image
import requests
from io import BytesIO
import ollama


OLLAMA_MODEL = "qwen2.5:7b"


# 设置设备
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"--- 正在初始化 ---\n设备: {device}")

# 加载 CLIP 模型
print("加载 CLIP 模型中... ")
model, preprocess = clip.load("ViT-B/32", device=device)


# 定义一个函数：让 Ollama 生成描述
def get_visual_description(class_name):
    print(f"正在询问 Ollama ({OLLAMA_MODEL}) 关于 '{class_name}' 的特征...")

    # 构造提示词 (Prompt Engineering 是你毕设的重点！)
    # 我们要求模型只输出视觉特征，简短一点
    prompt = f"Describe the visual appearance of a {class_name} in one short sentence. Focus on colors and shapes."

    try:
        response = ollama.chat(model=OLLAMA_MODEL, messages=[
            {'role': 'user', 'content': prompt},
        ])
        description = response['message']['content']
        print(f"  -> Ollama 回答: {description}")
        return description
    except Exception as e:
        print(f"  -> Ollama 调用失败: {e}")
        return f"A photo of a {class_name}"  # 失败时的保底策略


# 准备测试数据
url = "https://images.unsplash.com/photo-1522069169874-c58ec4b76be5?ixlib=rb-1.2.1&auto=format&fit=crop&w=800&q=80"
image = preprocess(Image.open(BytesIO(requests.get(url).content))).unsqueeze(0).to(device)

# 要区分的类别
classes = ["goldfish", "tiger shark", "hammerhead shark"]

# 生成辅助文本
print("\n--- 阶段 1: 大模型生成文本辅助 ---")
descriptions = []
for c in classes:
    # 你的创新点：自动化生成描述
    desc = get_visual_description(c)
    descriptions.append(desc)

# CLIP 推理
print("\n--- 阶段 2: CLIP 图像分类 ---")
text_inputs = torch.cat([clip.tokenize(desc) for desc in descriptions]).to(device)

with torch.no_grad():
    image_features = model.encode_image(image)
    text_features = model.encode_text(text_inputs)

    # 归一化
    image_features /= image_features.norm(dim=-1, keepdim=True)
    text_features /= text_features.norm(dim=-1, keepdim=True)

    # 计算相似度概率
    similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)

# 输出结果
print("\n--- 最终预测结果 ---")
probs = similarity.cpu().numpy()[0]
for i, class_name in enumerate(classes):
    print(f"类别: {class_name:<15} | 概率: {probs[i]:.4f} | 辅助描述: {descriptions[i]}")

best_idx = probs.argmax()
print(f"\n最终判定为: {classes[best_idx]} (置信度 {probs[best_idx] * 100:.1f}%)")