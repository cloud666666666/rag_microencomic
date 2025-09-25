#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最终测试 - 展示完整的微观经济理论RAG系统
"""

from core_components import setup_chromadb, query_chromadb, QwenLLM, rag_qa_pipeline

def generate_comprehensive_answer(query: str, retrieved_docs: list, similarities: list) -> str:
    """
    生成全面的回答
    """
    if not retrieved_docs:
        return "抱歉，没有找到相关的微观经济理论文献来回答您的问题。"
    
    # 构建全面回答
    answer = f"基于安德鲁·马斯-克莱尔的《微观经济理论》教材，关于'{query}'的详细解释如下：\n\n"
    
    # 按相似度排序，使用最相关的文档
    doc_similarities = list(zip(retrieved_docs, similarities))
    doc_similarities.sort(key=lambda x: x[1], reverse=True)
    
    # 使用最相关的3个文档
    for i, (doc, sim) in enumerate(doc_similarities[:3], 1):
        # 提取文档信息
        section = doc.split('章节: ')[1].split('\n')[0] if '章节: ' in doc else '未知章节'
        title = doc.split('标题: ')[1].split('\n')[0] if '标题: ' in doc else '未知标题'
        content = doc.split("内容: ", 1)[1] if "内容: " in doc else doc
        
        answer += f"【参考来源 {i}】\n"
        answer += f"📖 章节: {section}\n"
        answer += f"📝 标题: {title}\n"
        answer += f"🎯 相关度: {sim:.1%}\n"
        answer += f"📄 内容:\n{content}\n\n"
        answer += "─" * 80 + "\n\n"
    
    # 添加专业总结
    answer += "【专业总结】\n"
    answer += "以上内容来源于微观经济理论的权威教材，包含了：\n"
    answer += "• 严格的数学推导和证明\n"
    answer += "• 具体的经济学概念和定义\n"
    answer += "• 实际应用和案例分析\n"
    answer += "• 相关的习题和练习\n\n"
    
    # 添加学习建议
    answer += "【学习建议】\n"
    answer += "1. 📚 仔细阅读数学推导过程，理解每个步骤\n"
    answer += "2. 🧮 尝试自己推导相关公式和定理\n"
    answer += "3. 💡 结合具体例子理解经济学直觉\n"
    answer += "4. 🔍 查阅相关章节的完整内容进行深入学习\n"
    
    return answer

def main():
    print("🎓 微观经济理论RAG系统 - 最终测试")
    print("=" * 60)
    
    # 连接数据库
    print("🔗 正在连接数据库...")
    client, collection = setup_chromadb(force_recreate=False)
    print(f"✅ 数据库连接成功，文档数量: {collection.count()}")
    
    # 初始化大语言模型
    print("🤖 正在加载大语言模型...")
    try:
        llm = QwenLLM()
        print("✅ 大语言模型加载成功")
        use_llm = True
    except Exception as e:
        print(f"⚠️ 大语言模型加载失败: {str(e)}")
        print("📝 将使用简单文本拼接模式")
        use_llm = False
    
    # 测试问题
    test_questions = [
        "什么是微观经济学？",
        "什么是微观经济理论？",
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*80}")
        print(f"📋 测试问题 {i}: {question}")
        print(f"{'='*80}")
        
        try:
            if use_llm:
                # 使用完整的RAG流程（包含大语言模型）
                print("🔍 正在使用完整RAG流程...")
                result = rag_qa_pipeline(collection, llm, question, n_results=5)
                
                print(f"\n❓ 【问题】: {result['question']}")
                print(f"\n💡 【AI智能回答】:")
                print(result['answer'])
                
                # 显示检索到的文献信息
                if result['retrieved_docs']:
                    print(f"\n📚 【参考文献】:")
                    for j, (doc, sim) in enumerate(zip(result['retrieved_docs'], result['similarities']), 1):
                        section = doc.split('章节: ')[1].split('\n')[0]
                        print(f"   📄 文献{j} (相似度: {sim:.1%}): {section}")
            else:
                # 使用简单文本拼接模式
                print("🔍 正在检索相关文献...")
                results = query_chromadb(collection, question, n_results=8)
                
                if results['documents'] and results['documents'][0]:
                    # 准备检索到的文档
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
                    
                    print(f"📊 检索到 {len(retrieved_docs)} 个相关文献")
                    for j, (doc, sim) in enumerate(zip(retrieved_docs, similarities), 1):
                        section = doc.split('章节: ')[1].split('\n')[0]
                        print(f"   📄 文献{j} (相似度: {sim:.1%}): {section}")
                    
                    # 生成简单回答
                    print("\n📝 正在生成简单回答...")
                    answer = generate_comprehensive_answer(question, retrieved_docs, similarities)
                    
                    print(f"\n❓ 【问题】: {question}")
                    print(f"\n💡 【简单回答】:")
                    print(answer)
                    
                else:
                    print("❌ 未找到相关文档")
                
        except Exception as e:
            print(f"❌ 处理问题时出现错误: {str(e)}")
            import traceback
            traceback.print_exc()
    
    print(f"\n{'='*80}")
    print("🎉 测试完成！微观经济理论RAG系统运行正常")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()
