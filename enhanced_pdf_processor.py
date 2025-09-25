#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强版PDF处理工具
专门处理扫描件PDF和包含图表的数据分析文档
支持OCR文本提取、图表识别和描述
"""

import os
import fitz  # PyMuPDF
import argparse
from typing import List, Optional, Dict, Tuple
import json
from PIL import Image
import io
import base64

# OCR相关库
try:
    import pytesseract
    from pytesseract import Output
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    print("警告：未安装pytesseract，OCR功能不可用")

# 图表识别相关库
try:
    import cv2
    import numpy as np
    CHART_ANALYSIS_AVAILABLE = True
except ImportError:
    CHART_ANALYSIS_AVAILABLE = False
    # 创建占位符以避免NameError
    class np:
        @staticmethod
        def array(*args, **kwargs):
            return []
        @staticmethod
        def arctan2(*args, **kwargs):
            return 0
        @staticmethod
        def pi():
            return 3.14159
    print("警告：未安装opencv-python，图表分析功能不可用")


class EnhancedPDFProcessor:
    """
    增强版PDF处理器
    支持扫描件OCR、图表识别和混合内容处理
    """
    
    def __init__(self, 
                 ocr_language: str = 'chi_sim+eng',  # 中英文OCR
                 chart_detection: bool = True,
                 min_chart_area: int = 1000):
        """
        初始化处理器
        
        :param ocr_language: OCR语言设置
        :param chart_detection: 是否启用图表检测
        :param min_chart_area: 最小图表面积阈值
        """
        self.ocr_language = ocr_language
        self.chart_detection = chart_detection and CHART_ANALYSIS_AVAILABLE
        self.min_chart_area = min_chart_area
        
        if not OCR_AVAILABLE:
            print("警告：OCR功能不可用，将只处理文本型PDF")
    
    def extract_text_with_ocr(self, pdf_path: str) -> Dict:
        """
        使用OCR从扫描件PDF中提取文本
        
        :param pdf_path: PDF文件路径
        :return: 包含文本和元数据的字典
        """
        if not OCR_AVAILABLE:
            raise ImportError("需要安装pytesseract才能使用OCR功能")
        
        result = {
            'text': '',
            'pages': [],
            'charts': [],
            'metadata': {
                'total_pages': 0,
                'text_pages': 0,
                'chart_pages': 0,
                'processing_method': 'OCR'
            }
        }
        
        try:
            with fitz.open(pdf_path) as doc:
                result['metadata']['total_pages'] = len(doc)
                
                for page_num in range(len(doc)):
                    page = doc[page_num]
                    print(f"  处理第 {page_num + 1} 页 (OCR)...")
                    
                    # 将页面转换为图像
                    mat = fitz.Matrix(2.0, 2.0)  # 提高分辨率
                    pix = page.get_pixmap(matrix=mat)
                    img_data = pix.tobytes("png")
                    
                    # 转换为PIL图像
                    image = Image.open(io.BytesIO(img_data))
                    
                    # OCR文本提取
                    ocr_data = pytesseract.image_to_data(
                        image, 
                        lang=self.ocr_language,
                        output_type=Output.DICT
                    )
                    
                    # 提取文本
                    page_text = pytesseract.image_to_string(
                        image, 
                        lang=self.ocr_language
                    )
                    
                    # 检测图表
                    charts_info = []
                    if self.chart_detection:
                        charts_info = self._detect_charts_in_image(image, page_num + 1)
                        result['charts'].extend(charts_info)
                    
                    # 保存页面信息
                    page_info = {
                        'page_number': page_num + 1,
                        'text': page_text.strip(),
                        'text_length': len(page_text.strip()),
                        'charts': charts_info,
                        'has_text': len(page_text.strip()) > 50,
                        'has_charts': len(charts_info) > 0
                    }
                    
                    result['pages'].append(page_info)
                    
                    if page_info['has_text']:
                        result['text'] += f"\n--- 第{page_num + 1}页 ---\n{page_text}\n"
                        result['metadata']['text_pages'] += 1
                    
                    if page_info['has_charts']:
                        result['metadata']['chart_pages'] += 1
                
        except Exception as e:
            print(f"  OCR处理错误：{str(e)}")
            raise
        
        return result
    
    def _detect_charts_in_image(self, image: Image.Image, page_num: int) -> List[Dict]:
        """
        检测图像中的图表
        
        :param image: PIL图像对象
        :param page_num: 页码
        :return: 图表信息列表
        """
        if not CHART_ANALYSIS_AVAILABLE:
            return []
        
        charts = []
        
        try:
            # 转换为OpenCV格式
            cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            
            # 检测矩形区域（可能的图表）
            edges = cv2.Canny(gray, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for i, contour in enumerate(contours):
                area = cv2.contourArea(contour)
                if area > self.min_chart_area:
                    # 获取边界框
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # 分析区域内容
                    roi = gray[y:y+h, x:x+w]
                    
                    # 简单的图表类型检测
                    chart_type = self._classify_chart_type(roi)
                    
                    chart_info = {
                        'chart_id': f"page_{page_num}_chart_{i+1}",
                        'page_number': page_num,
                        'bbox': [x, y, w, h],
                        'area': area,
                        'chart_type': chart_type,
                        'description': f"第{page_num}页的{chart_type}图表"
                    }
                    
                    charts.append(chart_info)
        
        except Exception as e:
            print(f"    图表检测错误：{str(e)}")
        
        return charts
    
    def _classify_chart_type(self, roi) -> str:
        """
        简单的图表类型分类
        
        :param roi: 图表区域图像
        :return: 图表类型
        """
        if not CHART_ANALYSIS_AVAILABLE:
            return "未知图表"
        
        try:
            # 计算图像特征
            edges = cv2.Canny(roi, 50, 150)
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, minLineLength=30, maxLineGap=10)
            
            if lines is not None:
                # 检测直线数量
                horizontal_lines = 0
                vertical_lines = 0
                
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
                    
                    if abs(angle) < 15 or abs(angle - 180) < 15:
                        horizontal_lines += 1
                    elif abs(angle - 90) < 15 or abs(angle + 90) < 15:
                        vertical_lines += 1
                
                # 根据线条特征判断图表类型
                if horizontal_lines > 3 and vertical_lines > 3:
                    return "表格"
                elif horizontal_lines > 2:
                    return "柱状图或折线图"
                else:
                    return "其他图表"
            else:
                return "图像或复杂图表"
        
        except Exception as e:
            return "未知图表"
    
    def extract_mixed_content(self, pdf_path: str) -> Dict:
        """
        提取混合内容（文本+图表）
        
        :param pdf_path: PDF文件路径
        :return: 混合内容结果
        """
        print(f"开始处理混合内容PDF: {os.path.basename(pdf_path)}")
        
        # 首先尝试直接文本提取
        try:
            with fitz.open(pdf_path) as doc:
                direct_text = ""
                for page in doc:
                    page_text = page.get_text("text")
                    if page_text.strip():
                        direct_text += page_text + "\n"
                
                # 如果直接提取的文本足够多，使用直接提取
                if len(direct_text.strip()) > 1000:
                    print("  检测到文本型PDF，使用直接文本提取")
                    return self._process_direct_text(doc, direct_text)
        except Exception as e:
            print(f"  直接文本提取失败: {str(e)}")
        
        # 否则使用OCR
        print("  使用OCR处理扫描件")
        return self.extract_text_with_ocr(pdf_path)
    
    def _process_direct_text(self, doc, text: str) -> Dict:
        """
        处理直接提取的文本
        
        :param doc: PDF文档对象
        :param text: 提取的文本
        :return: 处理结果
        """
        result = {
            'text': text,
            'pages': [],
            'charts': [],
            'metadata': {
                'total_pages': len(doc),
                'text_pages': len(doc),
                'chart_pages': 0,
                'processing_method': 'Direct'
            }
        }
        
        # 按页面分割文本
        for page_num in range(len(doc)):
            page = doc[page_num]
            page_text = page.get_text("text")
            
            page_info = {
                'page_number': page_num + 1,
                'text': page_text.strip(),
                'text_length': len(page_text.strip()),
                'charts': [],
                'has_text': len(page_text.strip()) > 10,
                'has_charts': False
            }
            
            result['pages'].append(page_info)
        
        return result


def process_economics_pdfs(pdf_dir: str, 
                          output_dir: str = "extracted_data",
                          overwrite: bool = False) -> Dict:
    """
    处理经济学PDF文件
    
    :param pdf_dir: PDF目录
    :param output_dir: 输出目录
    :param overwrite: 是否覆盖
    :return: 处理统计
    """
    if not os.path.exists(pdf_dir):
        raise FileNotFoundError(f"PDF目录不存在: {pdf_dir}")
    
    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 获取PDF文件
    pdf_files = [f for f in os.listdir(pdf_dir) if f.lower().endswith('.pdf')]
    
    if not pdf_files:
        print("未找到PDF文件")
        return {"processed": 0, "failed": 0, "files": []}
    
    print(f"找到 {len(pdf_files)} 个PDF文件")
    
    # 初始化处理器
    processor = EnhancedPDFProcessor()
    
    stats = {"processed": 0, "failed": 0, "files": []}
    
    for i, filename in enumerate(pdf_files, 1):
        pdf_path = os.path.join(pdf_dir, filename)
        base_name = os.path.splitext(filename)[0]
        
        print(f"\n[{i}/{len(pdf_files)}] 处理: {filename}")
        
        try:
            # 处理PDF
            result = processor.extract_mixed_content(pdf_path)
            
            # 保存文本文件
            txt_path = os.path.join(output_dir, f"{base_name}.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(result['text'])
            
            # 保存元数据
            metadata_path = os.path.join(output_dir, f"{base_name}_metadata.json")
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            
            # 统计信息
            char_count = len(result['text'])
            chart_count = len(result['charts'])
            
            print(f"  ✓ 成功处理")
            print(f"    字符数: {char_count:,}")
            print(f"    图表数: {chart_count}")
            print(f"    处理方式: {result['metadata']['processing_method']}")
            
            stats["processed"] += 1
            stats["files"].append({
                "pdf_file": filename,
                "txt_file": f"{base_name}.txt",
                "metadata_file": f"{base_name}_metadata.json",
                "status": "success",
                "char_count": char_count,
                "chart_count": chart_count,
                "processing_method": result['metadata']['processing_method']
            })
            
        except Exception as e:
            print(f"  ✗ 处理失败: {str(e)}")
            stats["failed"] += 1
            stats["files"].append({
                "pdf_file": filename,
                "status": "failed",
                "reason": str(e)
            })
    
    return stats


def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(
        description="增强版PDF处理工具 - 支持扫描件OCR和图表识别",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例：
  python enhanced_pdf_processor.py knowledge_data
  python enhanced_pdf_processor.py knowledge_data -o output_data --overwrite
  
功能特点：
  - 自动检测文本型PDF和扫描件PDF
  - 扫描件使用OCR提取文本
  - 识别和描述图表内容
  - 生成详细的元数据文件
        """
    )
    
    parser.add_argument("pdf_dir", help="PDF文件目录")
    parser.add_argument("-o", "--output", default="extracted_data", help="输出目录")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在文件")
    
    args = parser.parse_args()
    
    try:
        stats = process_economics_pdfs(
            pdf_dir=args.pdf_dir,
            output_dir=args.output,
            overwrite=args.overwrite
        )
        
        # 打印结果
        print(f"\n{'='*60}")
        print("处理完成")
        print(f"{'='*60}")
        print(f"总文件数: {stats['processed'] + stats['failed']}")
        print(f"成功处理: {stats['processed']}")
        print(f"处理失败: {stats['failed']}")
        
        if stats['files']:
            print(f"\n详细结果:")
            for file_info in stats['files']:
                if file_info['status'] == 'success':
                    print(f"  ✓ {file_info['pdf_file']}")
                    print(f"    文本: {file_info['txt_file']}")
                    print(f"    元数据: {file_info['metadata_file']}")
                    print(f"    字符数: {file_info['char_count']:,}")
                    print(f"    图表数: {file_info['chart_count']}")
                    print(f"    处理方式: {file_info['processing_method']}")
                else:
                    print(f"  ✗ {file_info['pdf_file']} - {file_info['reason']}")
        
    except Exception as e:
        print(f"错误: {str(e)}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
