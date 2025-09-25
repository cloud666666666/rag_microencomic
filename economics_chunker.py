#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
经济学文档分块器
专门针对经济理论、数据分析等学术文档设计的分块策略
"""

import re
import os
from typing import List, Dict, Optional
import json


class EconomicsChunker:
    """
    经济学文档分块器
    支持章节、概念、公式、图表等多种分块方式
    """
    
    def __init__(self, 
                 chunk_size: int = 1000,
                 overlap_size: int = 200,
                 min_chunk_size: int = 100):
        """
        初始化分块器
        
        :param chunk_size: 目标分块大小
        :param overlap_size: 重叠大小
        :param min_chunk_size: 最小分块大小
        """
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size
        self.min_chunk_size = min_chunk_size
        
        # 经济学相关模式
        self.patterns = {
            # 章节标题
            'chapter': r'^第[一二三四五六七八九十\d]+章\s*[：:]?\s*(.+)$',
            'section': r'^[0-9]+\.[0-9]*\s+(.+)$',
            'subsection': r'^[0-9]+\.[0-9]+\.[0-9]*\s+(.+)$',
            
            # 概念定义
            'definition': r'(定义|概念|含义)[：:]\s*(.+?)(?=\n|$)',
            
            # 定理和命题
            'theorem': r'(定理|命题|引理|推论)[0-9]*[：:]\s*(.+?)(?=\n|$)',
            
            # 公式
            'formula': r'(\$[^$]+\$|\\[a-zA-Z]+|数学公式)',
            
            # 图表引用
            'figure': r'(图|表|图表)[0-9]+[：:]\s*(.+?)(?=\n|$)',
            
            # 例子
            'example': r'(例|例子|示例)[0-9]*[：:]\s*(.+?)(?=\n|$)',
            
            # 经济学关键词
            'economics_keywords': r'(需求|供给|均衡|效用|偏好|生产|成本|市场|竞争|垄断|博弈|均衡|福利|效率|帕累托|纳什|瓦尔拉斯)',
        }
    
    def chunk_by_structure(self, text: str, source_file: str) -> List[Dict[str, str]]:
        """
        按文档结构分块
        
        :param text: 输入文本
        :param source_file: 源文件名
        :return: 分块列表
        """
        chunks = []
        lines = text.split('\n')
        
        current_chunk = {
            'content': '',
            'title': '',
            'chunk_type': 'text',
            'section': '未知',
            'page_start': 1,
            'page_end': 1
        }
        
        current_section = '前言'
        page_num = 1
        
        for i, line in enumerate(lines):
            line = line.strip()
            
            # 检测页码
            if re.match(r'^\d+$', line) and len(line) <= 3:
                page_num = int(line)
                continue
            
            # 检测章节
            chapter_match = re.match(self.patterns['chapter'], line)
            if chapter_match:
                # 保存当前块
                if current_chunk['content'].strip():
                    current_chunk['section'] = current_section
                    chunks.append(self._finalize_chunk(current_chunk, source_file))
                
                # 开始新章节
                current_section = chapter_match.group(1)
                current_chunk = {
                    'content': line + '\n',
                    'title': current_section,
                    'chunk_type': 'chapter',
                    'section': current_section,
                    'page_start': page_num,
                    'page_end': page_num
                }
                continue
            
            # 检测小节
            section_match = re.match(self.patterns['section'], line)
            if section_match:
                # 保存当前块
                if current_chunk['content'].strip():
                    current_chunk['section'] = current_section
                    chunks.append(self._finalize_chunk(current_chunk, source_file))
                
                # 开始新小节
                current_chunk = {
                    'content': line + '\n',
                    'title': section_match.group(1),
                    'chunk_type': 'section',
                    'section': current_section,
                    'page_start': page_num,
                    'page_end': page_num
                }
                continue
            
            # 检测特殊内容类型
            content_type = self._detect_content_type(line)
            if content_type != 'text':
                # 保存当前块
                if current_chunk['content'].strip():
                    current_chunk['section'] = current_section
                    chunks.append(self._finalize_chunk(current_chunk, source_file))
                
                # 开始特殊内容块
                current_chunk = {
                    'content': line + '\n',
                    'title': line[:50] + '...' if len(line) > 50 else line,
                    'chunk_type': content_type,
                    'section': current_section,
                    'page_start': page_num,
                    'page_end': page_num
                }
                continue
            
            # 添加到当前块
            current_chunk['content'] += line + '\n'
            current_chunk['page_end'] = page_num
            
            # 检查是否需要分割
            if len(current_chunk['content']) > self.chunk_size:
                # 保存当前块
                current_chunk['section'] = current_section
                chunks.append(self._finalize_chunk(current_chunk, source_file))
                
                # 开始新块（带重叠）
                overlap_text = self._get_overlap_text(current_chunk['content'])
                current_chunk = {
                    'content': overlap_text + line + '\n',
                    'title': f"{current_section} (续)",
                    'chunk_type': 'text',
                    'section': current_section,
                    'page_start': page_num,
                    'page_end': page_num
                }
        
        # 保存最后一个块
        if current_chunk['content'].strip():
            current_chunk['section'] = current_section
            chunks.append(self._finalize_chunk(current_chunk, source_file))
        
        return chunks
    
    def _detect_content_type(self, line: str) -> str:
        """
        检测内容类型
        
        :param line: 文本行
        :return: 内容类型
        """
        # 检测定义
        if re.search(self.patterns['definition'], line):
            return 'definition'
        
        # 检测定理
        if re.search(self.patterns['theorem'], line):
            return 'theorem'
        
        # 检测公式
        if re.search(self.patterns['formula'], line):
            return 'formula'
        
        # 检测图表
        if re.search(self.patterns['figure'], line):
            return 'figure'
        
        # 检测例子
        if re.search(self.patterns['example'], line):
            return 'example'
        
        return 'text'
    
    def _get_overlap_text(self, content: str) -> str:
        """
        获取重叠文本
        
        :param content: 内容
        :return: 重叠文本
        """
        if len(content) <= self.overlap_size:
            return content
        
        # 从末尾取重叠部分
        overlap = content[-self.overlap_size:]
        
        # 尝试在句号处分割
        sentences = overlap.split('。')
        if len(sentences) > 1:
            return '。'.join(sentences[1:]) + '。'
        
        return overlap
    
    def _finalize_chunk(self, chunk: Dict, source_file: str) -> Dict[str, str]:
        """
        完成分块处理
        
        :param chunk: 分块数据
        :param source_file: 源文件
        :return: 最终分块
        """
        # 清理内容
        content = chunk['content'].strip()
        
        # 提取关键词
        keywords = self._extract_keywords(content)
        
        # 生成元数据
        metadata = {
            'source_file': source_file,
            'chunk_type': chunk['chunk_type'],
            'section': chunk['section'],
            'title': chunk['title'],
            'page_start': chunk['page_start'],
            'page_end': chunk['page_end'],
            'content_length': len(content),
            'keywords': keywords,
            'has_formula': 'formula' in chunk['chunk_type'] or bool(re.search(self.patterns['formula'], content)),
            'has_economics_terms': bool(re.search(self.patterns['economics_keywords'], content))
        }
        
        return {
            'content': content,
            'metadata': metadata
        }
    
    def _extract_keywords(self, content: str) -> List[str]:
        """
        提取关键词
        
        :param content: 内容
        :return: 关键词列表
        """
        keywords = []
        
        # 提取经济学关键词
        economics_matches = re.findall(self.patterns['economics_keywords'], content)
        keywords.extend(economics_matches)
        
        # 提取其他重要词汇（简单实现）
        words = re.findall(r'[\u4e00-\u9fff]{2,}', content)
        word_freq = {}
        for word in words:
            if len(word) >= 2:
                word_freq[word] = word_freq.get(word, 0) + 1
        
        # 取频率最高的词
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        keywords.extend([word for word, freq in sorted_words[:5] if freq > 1])
        
        return list(set(keywords))[:10]  # 去重并限制数量
    
    def chunk_text_file(self, file_path: str) -> List[Dict[str, str]]:
        """
        处理文本文件
        
        :param file_path: 文件路径
        :return: 分块列表
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        source_file = os.path.basename(file_path)
        return self.chunk_by_structure(text, source_file)
    
    def save_chunks_to_file(self, chunks: List[Dict[str, str]], output_path: str):
        """
        保存分块结果到文件
        
        :param chunks: 分块列表
        :param output_path: 输出路径
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            for i, chunk in enumerate(chunks):
                f.write(f"=== 分块 {i+1} ===\n")
                f.write(f"类型: {chunk['metadata']['chunk_type']}\n")
                f.write(f"章节: {chunk['metadata']['section']}\n")
                f.write(f"标题: {chunk['metadata']['title']}\n")
                f.write(f"页码: {chunk['metadata']['page_start']}-{chunk['metadata']['page_end']}\n")
                f.write(f"关键词: {', '.join(chunk['metadata']['keywords'])}\n")
                f.write(f"内容长度: {chunk['metadata']['content_length']}\n")
                f.write(f"包含公式: {chunk['metadata']['has_formula']}\n")
                f.write(f"包含经济学术语: {chunk['metadata']['has_economics_terms']}\n")
                f.write(f"内容:\n{chunk['content']}\n")
                f.write("\n" + "="*50 + "\n\n")


def main():
    """
    测试函数
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="经济学文档分块器")
    parser.add_argument("input_file", help="输入文本文件")
    parser.add_argument("-o", "--output", help="输出文件路径")
    parser.add_argument("--chunk-size", type=int, default=1000, help="分块大小")
    parser.add_argument("--overlap", type=int, default=200, help="重叠大小")
    
    args = parser.parse_args()
    
    # 创建分块器
    chunker = EconomicsChunker(
        chunk_size=args.chunk_size,
        overlap_size=args.overlap
    )
    
    # 处理文件
    chunks = chunker.chunk_text_file(args.input_file)
    
    # 保存结果
    output_path = args.output or f"{os.path.splitext(args.input_file)[0]}_chunks.txt"
    chunker.save_chunks_to_file(chunks, output_path)
    
    print(f"分块完成: {len(chunks)} 个分块")
    print(f"结果保存到: {output_path}")
    
    # 打印统计信息
    chunk_types = {}
    for chunk in chunks:
        chunk_type = chunk['metadata']['chunk_type']
        chunk_types[chunk_type] = chunk_types.get(chunk_type, 0) + 1
    
    print(f"\n分块类型统计:")
    for chunk_type, count in chunk_types.items():
        print(f"  {chunk_type}: {count}")


if __name__ == "__main__":
    main()
