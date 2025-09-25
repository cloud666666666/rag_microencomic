#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG系统核心组件
包含向量数据库、嵌入模型、LLM等核心功能
"""

import os
import chromadb
from chromadb.config import Settings
import uuid
import json
from sentence_transformers import SentenceTransformer
import numpy as np
from chromadb.utils import embedding_functions
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


class BGE_M3_EmbeddingFunction:
    """
    只走本地 bge-m3；为文档/查询自动添加 instruction 前缀。
    """
    def __init__(self, model_path: str = "./models/BAAI_bge-m3", device: str = "cuda", 
                 max_seq_length: int = 512, batch_size: int = 64):
        self.model = SentenceTransformer(model_path, device=device)
        # 控长，防随机截断差异
        try:
            self.model.max_seq_length = max_seq_length
        except Exception:
            pass
        self.batch_size = batch_size

        # 官方推荐的 dense 指令前缀（中文法律文本强烈建议加）
        self.doc_prefix = "为这个句子生成表示用于检索："
        self.q_prefix   = "为这个句子生成表示用于检索："

    def _encode(self, texts):
        # 统一开启归一化，利于 cosine 相似度
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False
        ).tolist()

    # Chroma 会直接调用 __call__ 做文档向量
    def __call__(self, input):
        if isinstance(input, str):
            input = [input]
        docs = [self.doc_prefix + x for x in input]
        return self._encode(docs)

    # 你在主动查询时可显式用这个
    def embed_query(self, input):
        if isinstance(input, str):
            input = [input]
        return self._encode([self.q_prefix + x for x in input])

    def name(self):
        return "local-bge-m3"


def setup_chromadb(persist_directory: str = "./chroma_db",
                   model_path: str = "./models/BAAI_bge-m3", 
                   collection_name: str = "microeconomics_documents",
                   force_recreate: bool = False):

    client = chromadb.PersistentClient(
        path=persist_directory,
        settings=Settings(anonymized_telemetry=False)
    )
    
    # 如果强制重新创建，先删除现有集合
    if force_recreate:
        try:
            client.delete_collection(collection_name)
            print(f"已删除现有集合 {collection_name}，将重新创建")
        except Exception as e:
            print(f"删除集合时出现警告: {e}")
    
    embedding_function = BGE_M3_EmbeddingFunction(model_path=model_path, device="cuda")

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_function  # 只用自定义的！
    )
    return client, collection




def store_finance_chunks_to_chromadb(chunks, collection, source_file: str, batch_size: int = 20):
    """
    将金融理论分块结果存储到ChromaDB
    :param chunks: 分块列表
    :param collection: ChromaDB集合
    :param source_file: 源文件名
    :param batch_size: 批处理大小
    """
    print(f"正在处理 {len(chunks)} 个分块，批处理大小: {batch_size}")
    
    total_stored = 0
    
    # 分批处理
    for batch_start in range(0, len(chunks), batch_size):
        batch_end = min(batch_start + batch_size, len(chunks))
        batch_chunks = chunks[batch_start:batch_end]
        
        documents = []
        metadatas = []
        ids = []
        
        for i, chunk in enumerate(batch_chunks):
            # 准备文档内容
            doc_content = f"章节: {chunk['metadata']['section']}\n标题: {chunk['metadata']['title']}\n内容: {chunk['content']}"
            documents.append(doc_content)
            
            # 准备元数据
            metadata = {
                "source_file": source_file,
                "section": chunk['metadata']['section'],
                "title": chunk['metadata']['title'],
                "chunk_type": chunk['metadata']['chunk_type'],
                "page_start": chunk['metadata']['page_start'],
                "page_end": chunk['metadata']['page_end'],
                "chunk_index": batch_start + i,
                "content_length": chunk['metadata']['content_length'],
                "keywords": ", ".join(chunk['metadata']['keywords']) if isinstance(chunk['metadata']['keywords'], list) else chunk['metadata']['keywords'],
                "has_formula": chunk['metadata']['has_formula'],
                "has_economics_terms": chunk['metadata']['has_economics_terms']
            }
            metadatas.append(metadata)
            
            # 生成唯一ID
            chunk_id = f"{source_file}_{chunk['metadata']['chunk_type']}_{batch_start + i}"
            ids.append(chunk_id)
        
        print(f"正在处理批次 {batch_start//batch_size + 1}/{(len(chunks) + batch_size - 1)//batch_size} ({len(batch_chunks)} 个文档)...")
        
        # 批量添加到ChromaDB（ChromaDB会自动进行embedding）
        collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
        total_stored += len(batch_chunks)
        print(f"批次处理完成，已存储 {total_stored}/{len(chunks)} 个文档")
    
    print(f"所有embedding处理完成，共存储 {total_stored} 个文档")
    return total_stored


def query_chromadb(collection, query_text: str, n_results: int = 5):
    """
    查询ChromaDB
    :param collection: ChromaDB集合
    :param query_text: 查询文本
    :param n_results: 返回结果数量
    :return: 查询结果
    """
    results = collection.query(
        query_texts=[query_text],
        n_results=n_results
    )
    return results


class QwenLLM:
    """
    使用本地Qwen2.5-14B模型进行文本生成
    """
    def __init__(self, model_path: str = "./models/Qwen_Qwen2.5-14B-Instruct", device: str = "cuda"):
        print(f"正在加载Qwen模型: {model_path}")
        
        # 设置只使用指定的GPU
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # 使用GPU 1
        
        self.device = device
        self.model_path = model_path
        
        # 加载tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True
        )
        
        # 加载模型
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,  # 使用半精度节省显存
            device_map="auto",
            trust_remote_code=True,
            local_files_only=True
        )
        
        print("Qwen模型加载完成")
    
    def generate_response(self, prompt: str, max_new_tokens: int = 1024, temperature: float = 0.7) -> str:
        """
        生成回答
        :param prompt: 输入提示
        :param max_new_tokens: 最大新生成token数量
        :param temperature: 温度参数
        :return: 生成的回答
        """
        # 编码输入
        inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        
        # 检查输入长度
        input_length = inputs.shape[1]
        if input_length > 3000:  # 如果输入太长，截断
            print(f"⚠️ 输入长度 {input_length} 过长，截断到前3000个token")
            inputs = inputs[:, :3000]
        
        # 生成回答
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_new_tokens=max_new_tokens,  # 使用max_new_tokens而不是max_length
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.2,  # 增加重复惩罚
                attention_mask=torch.ones_like(inputs)  # 添加attention_mask
            )
        
        # 解码输出
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 移除输入部分，只返回生成的部分
        if prompt in response:
            response = response.replace(prompt, "").strip()
        
        # 清理回答，移除重复的结束语句
        unwanted_patterns = [
            "根据您的指示", "根据您的要求", "根据您的说明", "根据您的请求",
            "根据您的指令", "根据您的提示", "根据您的指导", "根据您的规定",
            "按照您的指示", "您的问题已得到解答", "我的任务已经完成",
            "我的回答已经结束", "回答已经结束", "回答到此结束",
            "回答到这里就结束了", "回答已经结束，不会再添加",
            "不会再添加任何额外的", "不会再添加额外内容",
            "不会再添加任何额外信息", "不会再添加任何额外内容",
            "###", "####", "如有其他问题", "如有疑问", "如有需求"
        ]
        
        # 找到第一个不需要的模式，截断回答
        for pattern in unwanted_patterns:
            if pattern in response:
                response = response.split(pattern)[0].strip()
                break
        
        return response


def create_microeconomics_qa_prompt(query: str, retrieved_docs: list) -> str:
    """
    创建微观经济理论问答的prompt模板
    :param query: 用户问题
    :param retrieved_docs: 检索到的相关文档
    :return: 完整的prompt
    """
    # 构建检索到的文档内容，限制长度
    context = ""
    for i, doc in enumerate(retrieved_docs[:3], 1):  # 只使用前3个最相关的文档
        # 截断每个文档的内容，避免过长
        doc_content = doc
        if len(doc_content) > 800:  # 限制每个文档最多800字符
            doc_content = doc_content[:800] + "..."
        context += f"【参考{i}】{doc_content}\n\n"
    
    prompt = f"""基于以下文献内容回答用户问题。回答要专业准确，回答完毕后立即停止，不要添加任何额外内容。

【文献】
{context}

【问题】
{query}

【回答】"""
    
    return prompt


def rag_qa_pipeline(collection, llm, query: str, n_results: int = 5, custom_prompt_func=None) -> dict:
    """
    完整的RAG问答流程
    :param collection: ChromaDB集合
    :param llm: LLM模型
    :param query: 用户问题
    :param n_results: 检索结果数量
    :param custom_prompt_func: 自定义prompt函数
    :return: 包含问题和回答的字典
    """
    print(f"\n=== RAG问答流程 ===")
    print(f"问题: {query}")
    
    # 1. 检索相关文档
    print("正在检索相关文献...")
    results = query_chromadb(collection, query, n_results=n_results)
    
    if not results['documents'] or not results['documents'][0]:
        return {
            "question": query,
            "answer": "抱歉，没有找到相关的微观经济理论文献来回答您的问题。",
            "retrieved_docs": [],
            "similarities": []
        }
    
    # 2. 准备检索到的文档
    retrieved_docs = []
    similarities = []
    
    for doc, metadata, distance in zip(
        results['documents'][0], 
        results['metadatas'][0], 
        results['distances'][0]
    ):
        # 提取内容
        content = doc.split("内容: ", 1)[1] if "内容: " in doc else doc
        retrieved_docs.append(f"章节: {metadata.get('section', '未知')}\n标题: {metadata.get('title', '未知')}\n内容: {content}")
        similarities.append(1 - distance)
    
    print(f"检索到 {len(retrieved_docs)} 个相关文献")
    for i, (doc, sim) in enumerate(zip(retrieved_docs, similarities), 1):
        section = doc.split('章节: ')[1].split('\n')[0]
        print(f"  文献{i} (相似度: {sim:.3f}): {section}")
    
    # 3. 构建prompt并生成回答
    print("正在生成回答...")
    if custom_prompt_func:
        prompt = custom_prompt_func(query, retrieved_docs)
    else:
        prompt = create_microeconomics_qa_prompt(query, retrieved_docs)
    
    try:
        answer = llm.generate_response(prompt, max_new_tokens=1024, temperature=0.7)
        print("回答生成完成")
    except Exception as e:
        print(f"生成回答时出错: {str(e)}")
        answer = f"抱歉，生成回答时出现错误: {str(e)}"
    
    return {
        "question": query,
        "answer": answer,
        "retrieved_docs": retrieved_docs,
        "similarities": similarities
    }
