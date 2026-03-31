#!/usr/bin/env python3
"""
select_passages.py - 从海事新闻语料中智能选取代表性段落

从6个语料文件中选取50+代表性段落，覆盖5类语言特征：
1. 术语和命名 (terminology)
2. 情态与义务力 (modality)
3. 句法复杂性 (syntactic_complexity)
4. 数值与单位 (numbers)
5. 多义词 (polysemy)
"""

import json
import re
import os
from pathlib import Path
from typing import List, Dict, Set, Tuple

# 语料文件路径
CORPUS_DIR = Path("/Users/wuxu/Desktop/eassay/论文数据")
OUTPUT_FILE = Path("/Users/wuxu/Desktop/eassay/experiments/selected_passages.json")

# 海事术语关键词
TERMINOLOGY_KEYWORDS = {
    # 认证相关
    'AiP', 'Approval in Principle', 'TQ', 'Technology Qualification',
    'HAZID', 'HAZOP', 'certification', 'certified', 'classification',
    # 法规标准
    'SOLAS', 'MARPOL', 'IMO', 'ISM', 'ISPS', 'MLC', 'STCW',
    'FuelEU Maritime', 'ETS', 'Emissions Trading System',
    # 船级社
    'ABS', 'DNV', 'Lloyd\'s Register', 'LR', 'ClassNK', 'BV', 'Bureau Veritas',
    'IACS', 'classification society',
    # 技术术语
    'SMR', 'Small Modular Reactor', 'digital twin', 'FPSO', 'FLNG', 'FSRU',
    'LNG', 'LPG', 'ammonia', 'methanol', 'hydrogen', 'carbon capture',
    'MASS', 'autonomous', 'automation', 'net-zero', 'decarbonization',
    'GHG', 'greenhouse gas', 'bunkering', 'PSC', 'Port State Control',
    'TEU', 'VLCC', 'VLOC', 'suezmax', 'aframax', 'bulbous bow',
    'biofouling', 'anti-fouling', 'AFS', 'ROV', 'UAV',
}

# 情态/义务力关键词
MODALITY_KEYWORDS = {
    'shall', 'should', 'must', 'may', 'might', 'can', 'could',
    'required to', 'required', 'mandatory', 'compulsory', 'obligatory',
    'prohibited', 'forbidden', 'not permitted', 'not allowed',
    'unless', 'provided that', 'subject to', 'in accordance with',
    'comply', 'compliance', 'regulation', 'regulations',
    'ensure', 'ensure that', 'verify', 'verification',
}

# 句法复杂性指标
SYNTACTIC_MARKERS = {
    # 从句引导词
    'which', 'that', 'who', 'whom', 'whose', 'where', 'when', 'while',
    'although', 'though', 'whereas', 'whereby', 'wherein',
    # 被动语态标志
    'is designed', 'was designed', 'are designed', 'were designed',
    'is expected', 'was expected', 'are expected', 'were expected',
    'is required', 'was required', 'are required', 'were required',
    'has been', 'have been', 'had been', 'will be', 'would be',
    'is being', 'are being', 'was being', 'were being',
    # 复杂连接词
    'in order to', 'so as to', 'as well as', 'in addition to',
    'with respect to', 'in terms of', 'in relation to',
    'not only', 'but also', 'either', 'neither', 'nor',
}

# 数值和单位模式
NUMERIC_PATTERNS = [
    r'\d+[\.,]?\d*\s*(?:TEU|MW|GW|kW|GWh|MWh|kWh|%|°C|°F|MPa|bar|kg|tonnes?|tons?|GT|DWT|meters?|m\b|km|nm|knots?|bpd|bcm)',
    r'\d+[\.,]?\d*\s*(?:billion|million|thousand)',
    r'USD\s*\d+[\.,]?\d*\s*(?:billion|million)?',
    r'\$\d+[\.,]?\d*\s*(?:billion|million)?',
    r'\d+[\.,]?\d*%',
    r'(?:not (?:less|more) than|at least|up to|exceeding?|maximum|minimum)\s+\d+',
    r'\d{4}(?:\s*[-–]\s*\d{4})?',  # 年份范围
    r'(?:≥|≤|>|<|>=|<=)\s*\d+',
]

# 海事领域多义词
POLYSEMY_WORDS = {
    'draft': ['船舶吃水', '草案', '汇票'],
    'trim': ['纵倾', '修剪', '调整'],
    'clearance': ['净空', '许可', '清关'],
    'class': ['船级', '等级', '类别'],
    'register': ['船籍登记', '登记册', '寄存器'],
    'berth': ['泊位', '铺位', '停泊'],
    'bridge': ['驾驶台', '桥梁', '过渡'],
    'port': ['港口', '左舷', '端口'],
    'hold': ['货舱', '持有', '保持'],
    'master': ['船长', '主要的', '掌握'],
    'log': ['航海日志', '原木', '记录'],
    'deck': ['甲板', '一副牌', '平台'],
    'bow': ['船首', '弓', '鞠躬'],
    'stern': ['船尾', '严厉的'],
    'way': ['航行', '方式', '道路'],
    'anchor': ['锚', '固定', '主播'],
    'charge': ['装货', '费用', '充电'],
    'discharge': ['卸货', '排放', '释放'],
    'service': ['航线', '服务', '维修'],
    'survey': ['检验', '调查', '勘测'],
}


def load_corpus_files() -> Dict[str, List[str]]:
    """加载所有语料文件，返回文件名到段落列表的映射"""
    corpus = {}
    txt_files = ['2.txt', '40.txt', '41.txt', '42.txt', '43.txt', '44.txt']
    
    for filename in txt_files:
        filepath = CORPUS_DIR / filename
        if filepath.exists():
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            # 按空行分割段落
            paragraphs = [p.strip() for p in re.split(r'\n\s*\n', content) if p.strip()]
            corpus[filename] = paragraphs
            print(f"Loaded {filename}: {len(paragraphs)} paragraphs")
    
    return corpus


def detect_terminology(text: str) -> Tuple[bool, List[str]]:
    """检测术语特征"""
    found_terms = []
    text_upper = text.upper()
    text_lower = text.lower()
    
    for term in TERMINOLOGY_KEYWORDS:
        if term.isupper():  # 缩写词
            if term in text:
                found_terms.append(term)
        else:
            if term.lower() in text_lower:
                found_terms.append(term)
    
    # 高密度术语判定：至少3个不同术语
    return len(found_terms) >= 3, found_terms


def detect_modality(text: str) -> Tuple[bool, List[str]]:
    """检测情态/义务力特征"""
    found_markers = []
    text_lower = text.lower()
    
    for marker in MODALITY_KEYWORDS:
        if marker.lower() in text_lower:
            found_markers.append(marker)
    
    # 至少2个情态标记
    return len(found_markers) >= 2, found_markers


def detect_syntactic_complexity(text: str) -> Tuple[bool, List[str]]:
    """检测句法复杂性"""
    markers_found = []
    text_lower = text.lower()
    
    for marker in SYNTACTIC_MARKERS:
        if marker.lower() in text_lower:
            markers_found.append(marker)
    
    # 计算句子长度（单词数）
    words = text.split()
    avg_sentence_len = len(words)
    
    # 复杂性判定：长句（>50词）或多个复杂标记
    is_complex = (avg_sentence_len > 50 and len(markers_found) >= 2) or len(markers_found) >= 4
    
    return is_complex, markers_found


def detect_numbers(text: str) -> Tuple[bool, List[str]]:
    """检测数值与单位特征"""
    found_numbers = []
    
    for pattern in NUMERIC_PATTERNS:
        matches = re.findall(pattern, text, re.IGNORECASE)
        found_numbers.extend(matches)
    
    # 至少2个数值表达
    return len(found_numbers) >= 2, found_numbers[:10]  # 限制返回数量


def detect_polysemy(text: str) -> Tuple[bool, List[str]]:
    """检测多义词特征"""
    found_words = []
    text_lower = text.lower()
    words_in_text = set(re.findall(r'\b\w+\b', text_lower))
    
    for word in POLYSEMY_WORDS.keys():
        if word in words_in_text:
            found_words.append(word)
    
    # 至少1个多义词
    return len(found_words) >= 1, found_words


def analyze_passage(text: str) -> Dict:
    """分析单个段落的语言特征"""
    features = []
    details = []
    
    has_term, term_list = detect_terminology(text)
    if has_term:
        features.append('terminology')
        details.append(f"Terms: {', '.join(term_list[:8])}")
    
    has_modal, modal_list = detect_modality(text)
    if has_modal:
        features.append('modality')
        details.append(f"Modality: {', '.join(modal_list[:5])}")
    
    has_syntax, syntax_list = detect_syntactic_complexity(text)
    if has_syntax:
        features.append('syntactic_complexity')
        details.append(f"Syntax markers: {', '.join(syntax_list[:5])}")
    
    has_numbers, num_list = detect_numbers(text)
    if has_numbers:
        features.append('numbers')
        details.append(f"Numbers: {', '.join(str(n) for n in num_list[:5])}")
    
    has_polysemy, poly_list = detect_polysemy(text)
    if has_polysemy:
        features.append('polysemy')
        details.append(f"Polysemy: {', '.join(poly_list)}")
    
    return {
        'features': features,
        'feature_details': '; '.join(details),
        'word_count': len(text.split())
    }


def select_passages(corpus: Dict[str, List[str]], target_count: int = 55) -> List[Dict]:
    """智能选取代表性段落"""
    all_passages = []
    
    # 收集所有段落及其分析结果
    for filename, paragraphs in corpus.items():
        for para in paragraphs:
            # 过滤太短或太长的段落
            word_count = len(para.split())
            if word_count < 25 or word_count > 600:
                continue
            
            # 过滤非英文内容（含中文的跳过）
            if re.search(r'[\u4e00-\u9fff]', para):
                continue
            
            analysis = analyze_passage(para)
            if analysis['features']:  # 只保留有特征的段落
                all_passages.append({
                    'source_file': filename,
                    'text': para,
                    'features': analysis['features'],
                    'feature_details': analysis['feature_details'],
                    'word_count': analysis['word_count'],
                    'feature_count': len(analysis['features'])
                })
    
    print(f"\nTotal passages with features: {len(all_passages)}")
    
    # 按特征数量和特征覆盖度排序选择
    # 优先选择多特征段落，同时确保各类特征都有覆盖
    
    selected = []
    selected_texts = set()  # 避免重复
    feature_coverage = {
        'terminology': 0,
        'modality': 0,
        'syntactic_complexity': 0,
        'numbers': 0,
        'polysemy': 0
    }
    
    # 先按特征数量降序排序
    all_passages.sort(key=lambda x: (-x['feature_count'], x['word_count']))
    
    # 第一轮：优先选择多特征段落（3+特征）
    for passage in all_passages:
        if len(selected) >= target_count:
            break
        text_hash = hash(passage['text'][:100])
        if text_hash in selected_texts:
            continue
        if passage['feature_count'] >= 3:
            selected.append(passage)
            selected_texts.add(text_hash)
            for feat in passage['features']:
                feature_coverage[feat] += 1
    
    # 第二轮：选择2+特征段落
    for passage in all_passages:
        if len(selected) >= target_count:
            break
        text_hash = hash(passage['text'][:100])
        if text_hash in selected_texts:
            continue
        if passage['feature_count'] >= 2:
            selected.append(passage)
            selected_texts.add(text_hash)
            for feat in passage['features']:
                feature_coverage[feat] += 1
    
    # 第三轮：补充覆盖不足的特征类别（单特征段落）
    min_coverage = 10
    for feat in ['terminology', 'modality', 'syntactic_complexity', 'numbers', 'polysemy']:
        if feature_coverage[feat] < min_coverage:
            for passage in all_passages:
                if len(selected) >= target_count + 10:  # 允许略微超出
                    break
                text_hash = hash(passage['text'][:100])
                if text_hash in selected_texts:
                    continue
                if feat in passage['features']:
                    selected.append(passage)
                    selected_texts.add(text_hash)
                    for f in passage['features']:
                        feature_coverage[f] += 1
                    if feature_coverage[feat] >= min_coverage:
                        break
    
    # 第四轮：如果还不够，继续添加任意特征段落
    for passage in all_passages:
        if len(selected) >= target_count:
            break
        text_hash = hash(passage['text'][:100])
        if text_hash in selected_texts:
            continue
        selected.append(passage)
        selected_texts.add(text_hash)
        for feat in passage['features']:
            feature_coverage[feat] += 1
    
    print(f"\nFeature coverage: {feature_coverage}")
    print(f"Selected {len(selected)} passages")
    
    # 添加ID并格式化输出
    results = []
    for i, passage in enumerate(selected, 1):
        results.append({
            'id': f'P{i:03d}',
            'source_file': passage['source_file'],
            'text': passage['text'],
            'features': passage['features'],
            'feature_details': passage['feature_details']
        })
    
    return results


def main():
    print("=" * 60)
    print("Maritime News Corpus Passage Selection")
    print("=" * 60)
    
    # 加载语料
    corpus = load_corpus_files()
    
    # 选取段落
    selected = select_passages(corpus, target_count=55)
    
    # 保存结果
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(selected, f, ensure_ascii=False, indent=2)
    
    print(f"\nSaved {len(selected)} passages to {OUTPUT_FILE}")
    
    # 打印统计信息
    print("\n" + "=" * 60)
    print("Selection Statistics")
    print("=" * 60)
    
    # 按来源文件统计
    source_counts = {}
    for p in selected:
        source_counts[p['source_file']] = source_counts.get(p['source_file'], 0) + 1
    print("\nBy source file:")
    for src, cnt in sorted(source_counts.items()):
        print(f"  {src}: {cnt} passages")
    
    # 按特征统计
    feature_counts = {}
    for p in selected:
        for f in p['features']:
            feature_counts[f] = feature_counts.get(f, 0) + 1
    print("\nBy feature (passages may have multiple):")
    for feat, cnt in sorted(feature_counts.items(), key=lambda x: -x[1]):
        print(f"  {feat}: {cnt} passages")
    
    # 显示前5个选中的段落示例
    print("\n" + "=" * 60)
    print("Sample Selected Passages (first 5)")
    print("=" * 60)
    for p in selected[:5]:
        print(f"\n[{p['id']}] Source: {p['source_file']}")
        print(f"Features: {p['features']}")
        print(f"Details: {p['feature_details']}")
        print(f"Text: {p['text'][:200]}...")


if __name__ == '__main__':
    main()
