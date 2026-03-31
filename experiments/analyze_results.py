#!/usr/bin/env python3
"""
analyze_results.py - 翻译结果分析

使用LLM评估翻译质量，标注错误类型，统计各场景表现。

错误类别:
1. terminology_error: 术语翻译不一致或错误
2. deontic_error: 义务力/情态力改变
3. syntactic_error: 句法错误（附着歧义、省略、增添）
4. numerical_error: 数值/单位/不等式方向错误
5. polysemy_error: 多义词选义错误
"""

import json
import time
import re
from pathlib import Path
from typing import Dict, List, Optional
from openai import OpenAI

# 配置
API_KEY = "sk-4f039b0287ff4c92a3597c69cad00007"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL = "qwen-plus"

INPUT_FILE = Path("/Users/wuxu/Desktop/eassay/experiments/results/translation_results.json")
SUMMARY_FILE = Path("/Users/wuxu/Desktop/eassay/experiments/results/analysis_summary.json")
DETAILS_FILE = Path("/Users/wuxu/Desktop/eassay/experiments/results/error_details.json")

API_DELAY = 1.5
MAX_RETRIES = 3

# 评估提示词
EVALUATION_PROMPT = """You are an expert maritime translation reviewer. Analyze the following English-to-Chinese translation of maritime news.

## Source Text (English):
{source}

## Translation (Chinese):
{translation}

## Passage Features:
{features}

## Evaluation Task:
Identify and classify any translation errors. For each error type, indicate:
- Whether an error exists (true/false)
- Severity: fatal (critical meaning change), major (significant issue), minor (small issue), or none
- Brief explanation if error exists

## Error Categories:
1. **terminology_error**: Terminology translated inconsistently or incorrectly (e.g., AiP, TQ, SOLAS, classification society terms)
2. **deontic_error**: Obligation/modal force changed (e.g., "shall" weakened to "should", "may" strengthened to "must")
3. **syntactic_error**: Syntax errors including attachment ambiguity, omission, or addition of content
4. **numerical_error**: Numbers, units, or inequalities translated incorrectly (e.g., wrong numbers, unit conversion, "≥" vs "≤")
5. **polysemy_error**: Polysemous word translated with wrong sense in maritime context (e.g., "draft" as document vs. ship's draft)

## Output Format (JSON):
{{
  "terminology_error": {{"exists": true/false, "severity": "none/minor/major/fatal", "details": "..."}},
  "deontic_error": {{"exists": true/false, "severity": "none/minor/major/fatal", "details": "..."}},
  "syntactic_error": {{"exists": true/false, "severity": "none/minor/major/fatal", "details": "..."}},
  "numerical_error": {{"exists": true/false, "severity": "none/minor/major/fatal", "details": "..."}},
  "polysemy_error": {{"exists": true/false, "severity": "none/minor/major/fatal", "details": "..."}},
  "overall_score": 1-5,
  "overall_comments": "..."
}}

Scoring guide:
- 5: Excellent, no errors
- 4: Good, minor issues only
- 3: Acceptable, some major issues
- 2: Poor, multiple major issues
- 1: Unacceptable, fatal errors

Respond ONLY with the JSON object, no additional text."""


def call_llm(client: OpenAI, prompt: str, retry_count: int = 0) -> Optional[str]:
    """调用LLM API"""
    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[{'role': 'user', 'content': prompt}],
            temperature=0.1,
        )
        return completion.choices[0].message.content
    except Exception as e:
        print(f"  API Error: {e}")
        if retry_count < MAX_RETRIES:
            print(f"  Retrying ({retry_count + 1}/{MAX_RETRIES})...")
            time.sleep(2 ** retry_count)
            return call_llm(client, prompt, retry_count + 1)
        return None


def parse_evaluation_response(response: str) -> Optional[Dict]:
    """解析LLM返回的评估JSON"""
    try:
        # 尝试直接解析
        return json.loads(response)
    except json.JSONDecodeError:
        # 尝试提取JSON块
        json_match = re.search(r'\{[\s\S]*\}', response)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
    return None


def evaluate_translation(client: OpenAI, source: str, translation: str, features: List[str]) -> Dict:
    """评估单个翻译"""
    prompt = EVALUATION_PROMPT.format(
        source=source,
        translation=translation,
        features=', '.join(features)
    )
    
    response = call_llm(client, prompt)
    
    if response:
        evaluation = parse_evaluation_response(response)
        if evaluation:
            return evaluation
    
    # 返回默认评估（解析失败时）
    return {
        "terminology_error": {"exists": False, "severity": "none", "details": "Evaluation failed"},
        "deontic_error": {"exists": False, "severity": "none", "details": "Evaluation failed"},
        "syntactic_error": {"exists": False, "severity": "none", "details": "Evaluation failed"},
        "numerical_error": {"exists": False, "severity": "none", "details": "Evaluation failed"},
        "polysemy_error": {"exists": False, "severity": "none", "details": "Evaluation failed"},
        "overall_score": 3,
        "overall_comments": "Evaluation parsing failed"
    }


def load_translation_results() -> List[Dict]:
    """加载翻译结果"""
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)


def analyze_results():
    """分析翻译结果"""
    print("=" * 60)
    print("Translation Quality Analysis")
    print("=" * 60)
    
    # 初始化（增加超时设置）
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=120)
    results = load_translation_results()
    print(f"Loaded {len(results)} translation results")
    
    scenarios = ['scenario_a', 'scenario_b', 'scenario_c', 'scenario_d']
    error_types = ['terminology_error', 'deontic_error', 'syntactic_error', 'numerical_error', 'polysemy_error']
    
    # 存储详细评估
    all_evaluations = []
    
    # 统计数据
    stats = {
        scenario: {
            'total': 0,
            'scores': [],
            'errors': {et: {'count': 0, 'fatal': 0, 'major': 0, 'minor': 0} for et in error_types}
        }
        for scenario in scenarios
    }
    
    total_evaluations = len(results) * len(scenarios)
    current = 0
    
    for i, result in enumerate(results):
        print(f"\n[{i+1}/{len(results)}] Analyzing {result['id']}...")
        
        evaluation_entry = {
            'id': result['id'],
            'source_text': result['source_text'],
            'features': result['features'],
            'evaluations': {}
        }
        
        for scenario in scenarios:
            current += 1
            translation = result['translations'].get(scenario, '')
            
            if not translation or translation == "[TRANSLATION FAILED]":
                print(f"  [{current}/{total_evaluations}] {scenario}: Skipped (no translation)")
                continue
            
            print(f"  [{current}/{total_evaluations}] {scenario}...", end=' ', flush=True)
            
            evaluation = evaluate_translation(
                client, 
                result['source_text'], 
                translation, 
                result['features']
            )
            
            evaluation_entry['evaluations'][scenario] = {
                'translation': translation,
                'evaluation': evaluation
            }
            
            # 更新统计
            stats[scenario]['total'] += 1
            score = evaluation.get('overall_score', 3)
            stats[scenario]['scores'].append(score)
            
            for et in error_types:
                error_info = evaluation.get(et, {})
                if error_info.get('exists', False):
                    stats[scenario]['errors'][et]['count'] += 1
                    severity = error_info.get('severity', 'minor')
                    if severity in ['fatal', 'major', 'minor']:
                        stats[scenario]['errors'][et][severity] += 1
            
            print(f"Score: {score}")
            time.sleep(API_DELAY)
        
        all_evaluations.append(evaluation_entry)
        
        # 定期保存
        if (i + 1) % 10 == 0:
            with open(DETAILS_FILE, 'w', encoding='utf-8') as f:
                json.dump(all_evaluations, f, ensure_ascii=False, indent=2)
            print(f"  [Progress saved]")
    
    # 计算汇总统计
    summary = {
        'total_passages': len(results),
        'scenarios': {}
    }
    
    for scenario in scenarios:
        s = stats[scenario]
        avg_score = sum(s['scores']) / len(s['scores']) if s['scores'] else 0
        
        scenario_summary = {
            'total_evaluated': s['total'],
            'average_score': round(avg_score, 2),
            'score_distribution': {
                '5_excellent': s['scores'].count(5),
                '4_good': s['scores'].count(4),
                '3_acceptable': s['scores'].count(3),
                '2_poor': s['scores'].count(2),
                '1_unacceptable': s['scores'].count(1)
            },
            'error_rates': {}
        }
        
        for et in error_types:
            error_stats = s['errors'][et]
            rate = (error_stats['count'] / s['total'] * 100) if s['total'] > 0 else 0
            scenario_summary['error_rates'][et] = {
                'count': error_stats['count'],
                'rate_percent': round(rate, 1),
                'by_severity': {
                    'fatal': error_stats['fatal'],
                    'major': error_stats['major'],
                    'minor': error_stats['minor']
                }
            }
        
        summary['scenarios'][scenario] = scenario_summary
    
    # 计算改善幅度
    summary['improvements'] = {}
    baseline_score = summary['scenarios']['scenario_a']['average_score']
    for scenario in ['scenario_b', 'scenario_c', 'scenario_d']:
        scenario_score = summary['scenarios'][scenario]['average_score']
        improvement = scenario_score - baseline_score
        summary['improvements'][f'{scenario}_vs_baseline'] = {
            'score_improvement': round(improvement, 2),
            'percent_improvement': round(improvement / baseline_score * 100, 1) if baseline_score else 0
        }
    
    # 保存结果
    with open(SUMMARY_FILE, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    with open(DETAILS_FILE, 'w', encoding='utf-8') as f:
        json.dump(all_evaluations, f, ensure_ascii=False, indent=2)
    
    # 打印汇总
    print("\n" + "=" * 60)
    print("Analysis Summary")
    print("=" * 60)
    
    print(f"\nTotal passages analyzed: {summary['total_passages']}")
    
    print("\n--- Average Scores by Scenario ---")
    for scenario in scenarios:
        s = summary['scenarios'][scenario]
        print(f"{scenario}: {s['average_score']:.2f} (n={s['total_evaluated']})")
    
    print("\n--- Error Rates by Scenario ---")
    for scenario in scenarios:
        s = summary['scenarios'][scenario]
        print(f"\n{scenario}:")
        for et, er in s['error_rates'].items():
            print(f"  {et}: {er['rate_percent']:.1f}% ({er['count']} cases)")
    
    print("\n--- Improvements vs Baseline ---")
    for key, imp in summary['improvements'].items():
        print(f"{key}: +{imp['score_improvement']:.2f} ({imp['percent_improvement']:+.1f}%)")
    
    print(f"\nResults saved to:")
    print(f"  Summary: {SUMMARY_FILE}")
    print(f"  Details: {DETAILS_FILE}")


def main():
    analyze_results()


if __name__ == '__main__':
    main()
