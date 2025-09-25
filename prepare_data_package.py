#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据包准备脚本
将PDF文件和提取的数据打包，用于GitHub Releases
"""

import os
import zipfile
import shutil
from datetime import datetime

def create_data_package():
    """创建数据包"""
    print("📦 正在创建数据包...")
    
    # 创建临时目录
    temp_dir = "data_package"
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    os.makedirs(temp_dir)
    
    # 复制PDF文件
    knowledge_data_dir = "knowledge_data"
    if os.path.exists(knowledge_data_dir):
        print("📄 复制PDF文件...")
        shutil.copytree(knowledge_data_dir, os.path.join(temp_dir, "knowledge_data"))
    
    # 复制提取的数据
    extracted_data_dir = "extracted_data"
    if os.path.exists(extracted_data_dir):
        print("📊 复制提取的数据...")
        shutil.copytree(extracted_data_dir, os.path.join(temp_dir, "extracted_data"))
    
    # 创建说明文件
    readme_content = """# 微观经济理论RAG系统 - 数据包

## 内容说明

### knowledge_data/
包含原始PDF文档：
- 微观经济理论 上册 安德鲁·马斯-克莱尔 可复制搜索.pdf
- 微观经济理论 下册 安德鲁·马斯-克莱尔 可复制搜索.pdf

### extracted_data/
包含处理后的数据：
- processing_report.json - 处理报告
- *.txt - 提取的文本文件
- *_metadata.json - 元数据文件

## 使用方法

1. 下载此数据包
2. 解压到项目根目录
3. 运行 `python final_test.py` 开始使用

## 注意事项

- 确保已安装所有依赖包
- 需要下载模型文件（约30GB）
- 建议使用GPU加速

生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    with open(os.path.join(temp_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme_content)
    
    # 创建zip文件
    zip_filename = f"microeconomics_rag_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip"
    print(f"🗜️ 创建压缩包: {zip_filename}")
    
    with zipfile.ZipFile(zip_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(temp_dir):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, temp_dir)
                zipf.write(file_path, arcname)
    
    # 清理临时目录
    shutil.rmtree(temp_dir)
    
    print(f"✅ 数据包创建完成: {zip_filename}")
    print(f"📊 文件大小: {os.path.getsize(zip_filename) / (1024*1024):.1f} MB")
    
    return zip_filename

if __name__ == "__main__":
    create_data_package()
