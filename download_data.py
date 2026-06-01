import os
from datasets import load_dataset

# ================= 配置区 =================
# 1. 设置缓存路径到数据盘 (AutoDL的数据盘通常是 autodl-tmp)
# 这样下载的大文件才不会把系统盘(root)撑爆
CACHE_DIR = "/root/autodl-tmp/hf_cache"

# 确保目录存在
os.makedirs(CACHE_DIR, exist_ok=True)
# =========================================

def download_and_test():
    print(f"🚀 开始下载 wikitext 数据集，缓存路径: {CACHE_DIR}")
    print("由于开启了学术加速，速度应该很快...")

    # 加载 wikitext-2 (Raw 版本，适合做 LM 输入)
    # split="train" 表示只下载训练集
    dataset = load_dataset(
        "wikitext", 
        "wikitext-2-raw-v1", 
        split="train", 
        cache_dir=CACHE_DIR
    )

    print("✅ 下载完成！")
    print(f"数据集大小: {len(dataset)} 行")
    
    # 打印前 3 条看看长什么样
    print("\n--- 数据预览 ---")
    count = 0
    for item in dataset:
        text = item['text'].strip()
        if len(text) > 50: # 过滤掉太短的标题
            print(f"样本: {text[:100]}...")
            count += 1
            if count >= 3:
                break

if __name__ == "__main__":
    download_and_test()