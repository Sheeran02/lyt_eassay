#!/usr/bin/env python3
"""
run_translation.py - 执行翻译实验

对每个选取的段落，在4种场景下调用LLM翻译成中文：
- Scenario A (Baseline): 直接翻译
- Scenario B (Terminology Constraints): 加入海事术语表
- Scenario C (Terminology + RAG): B + 权威来源上下文
- Scenario D (Full Workflow): C + 结构化翻译指令
"""

import json
import time
import sys
from pathlib import Path
from typing import Dict, List, Optional
from openai import OpenAI

# 配置
API_KEY = "sk-4f039b0287ff4c92a3597c69cad00007"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL = "qwen-plus"

INPUT_FILE = Path("/Users/wuxu/Desktop/eassay/experiments/selected_passages.json")
OUTPUT_FILE = Path("/Users/wuxu/Desktop/eassay/experiments/results/translation_results.json")

# API延迟（秒）
API_DELAY = 1.5
MAX_RETRIES = 3

# 术语表
TERMINOLOGY_GLOSSARY = """- AiP = 原则性认可
- TQ = 技术认证
- SOLAS = 国际海上人命安全公约
- HAZID = 危害识别
- HAZOP = 危害与可操作性分析
- SMR = 小型模块化反应堆
- TEU = 标准箱
- digital twin = 数字孪生
- classification society = 船级社
- ABS = 美国船级社
- DNV = 挪威船级社
- LR = 劳氏船级社
- ClassNK = 日本海事协会
- BV = 法国船级社
- IMO = 国际海事组织
- IACS = 国际船级社协会
- MASS = 海上自主水面船舶
- PSC = 港口国监督检查
- FuelEU Maritime = 欧盟船用燃料法规
- ETS = 排放交易体系
- LNG = 液化天然气
- LPG = 液化石油气
- FPSO = 浮式生产储卸油装置
- FLNG = 浮式液化天然气装置
- FSRU = 浮式储存再气化装置
- GHG = 温室气体
- net-zero = 净零排放
- bunkering = 加注燃料
- methanol = 甲醇
- ammonia = 氨
- hydrogen = 氢
- carbon capture = 碳捕获
- CCS = 碳捕获与封存
- VLCC = 超大型油轮
- VLOC = 超大型矿砂船
- suezmax = 苏伊士型油轮
- aframax = 阿芙拉型油轮
- bulbous bow = 球鼻艏
- biofouling = 生物污损
- ROV = 水下机器人
- UAV = 无人机
- MoU = 谅解备忘录
- AFS = 防污底系统
- CIC = 集中检查活动
- shall = 应当（表强制义务）
- should = 宜（表建议）
- may = 可以（表许可）"""

# 参考上下文
REFERENCE_CONTEXT = """The following authoritative excerpts provide context for accurate translation:
- SOLAS (International Convention for the Safety of Life at Sea) Chapter VIII addresses nuclear ships safety requirements
- An Approval in Principle (AiP) is an independent assessment confirming design feasibility with no significant technical barriers
- Technology Qualification (TQ) is a systematic process for qualifying novel technologies not fully covered by existing standards
- The IMO Net-Zero Framework aims to achieve net-zero GHG emissions from international shipping by or around 2050
- Classification societies (船级社) are non-governmental organizations that establish and maintain technical standards for ships
- FuelEU Maritime requires ships to progressively reduce GHG intensity of energy used onboard
- The EU ETS (Emissions Trading System) requires shipping companies to buy allowances for CO2 emissions
- HAZID (Hazard Identification) is a systematic technique to identify potential hazards in a system or process
- A digital twin is a virtual replica of physical assets that enables real-time monitoring and predictive maintenance
- MASS (Maritime Autonomous Surface Ships) refers to vessels capable of operating with varying degrees of autonomy"""

# 翻译规则
TRANSLATION_RULES = """1. DEONTIC MODALITY: Preserve exact obligation strength - "shall" → "应当"(mandatory), "should" → "宜"(recommended), "may" → "可以"(permitted). Never weaken or strengthen deontic force.
2. NUMBERS AND UNITS: Copy all numbers, units, and inequality expressions exactly. Do not convert units. Preserve "not less than", "not exceeding", "≥", "≤" precisely.
3. CONDITIONAL LOGIC: Translate "unless", "provided that", "subject to" with exact logical scope. Do not simplify or merge conditions.
4. PROPER NOUNS: Keep organization names (ABS, DNV, IMO), platform names (EagleTwin, MyFreedom, Xcelerator), standard names (SOLAS, OCX) in original form.
5. SENTENCE STRUCTURE: Translate clause by clause. Do not compress or merge sentences. Preserve all modifiers and qualifications.
6. After translation, verify: (a) all numbers match source, (b) all abbreviations are consistent, (c) no information is omitted or added."""


def create_prompt_a(text: str) -> str:
    """Scenario A: Baseline - 直接翻译"""
    return f"""Translate the following maritime news text from English to Chinese:

{text}"""


def create_prompt_b(text: str) -> str:
    """Scenario B: Terminology Constraints - 加入海事术语表"""
    return f"""Translate the following maritime news text from English to Chinese.
You MUST follow this terminology glossary strictly:
{TERMINOLOGY_GLOSSARY}

{text}"""


def create_prompt_c(text: str) -> str:
    """Scenario C: Terminology + RAG - B + 权威来源上下文"""
    return f"""Translate the following maritime news text from English to Chinese.

[Terminology Glossary]
{TERMINOLOGY_GLOSSARY}

[Reference Context]
{REFERENCE_CONTEXT}

Based on the glossary and reference context above, translate:
{text}"""


def create_prompt_d(text: str) -> str:
    """Scenario D: Full Workflow - C + 结构化翻译指令"""
    return f"""You are a professional maritime translator. Translate the following maritime news text from English to Chinese following these strict rules:

[Terminology Glossary]
{TERMINOLOGY_GLOSSARY}

[Reference Context]
{REFERENCE_CONTEXT}

[Translation Rules]
{TRANSLATION_RULES}

Translate:
{text}"""


def call_llm(client: OpenAI, prompt: str, retry_count: int = 0) -> Optional[str]:
    """调用LLM API进行翻译"""
    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[{'role': 'user', 'content': prompt}],
            temperature=0.3,  # 降低随机性以获得更稳定的翻译
        )
        return completion.choices[0].message.content
    except Exception as e:
        print(f"  API Error: {e}")
        if retry_count < MAX_RETRIES:
            print(f"  Retrying ({retry_count + 1}/{MAX_RETRIES})...")
            time.sleep(2 ** retry_count)  # 指数退避
            return call_llm(client, prompt, retry_count + 1)
        return None


def load_passages() -> List[Dict]:
    """加载选取的段落"""
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_results(results: List[Dict]):
    """保存翻译结果"""
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def run_translation_experiment():
    """运行翻译实验"""
    print("=" * 60)
    print("Maritime News Translation Experiment")
    print("=" * 60)
    
    # 初始化客户端（增加超时设置）
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=120)
    
    # 加载段落
    passages = load_passages()
    print(f"Loaded {len(passages)} passages")
    
    # 检查是否有之前的进度
    results = []
    completed_ids = set()
    if OUTPUT_FILE.exists():
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            results = json.load(f)
            completed_ids = {r['id'] for r in results}
        print(f"Resuming from previous run: {len(completed_ids)} already completed")
    
    # 场景配置
    scenarios = [
        ('scenario_a', 'Baseline', create_prompt_a),
        ('scenario_b', 'Terminology', create_prompt_b),
        ('scenario_c', 'Term+RAG', create_prompt_c),
        ('scenario_d', 'Full Workflow', create_prompt_d),
    ]
    
    total_calls = len(passages) * len(scenarios)
    current_call = 0
    
    for i, passage in enumerate(passages):
        if passage['id'] in completed_ids:
            print(f"[{i+1}/{len(passages)}] {passage['id']} - Already completed, skipping")
            current_call += len(scenarios)
            continue
        
        print(f"\n[{i+1}/{len(passages)}] Processing {passage['id']}...")
        print(f"  Source: {passage['source_file']}, Features: {passage['features']}")
        
        result = {
            'id': passage['id'],
            'source_text': passage['text'],
            'features': passage['features'],
            'translations': {}
        }
        
        for scenario_key, scenario_name, prompt_func in scenarios:
            current_call += 1
            print(f"  [{current_call}/{total_calls}] {scenario_name}...", end=' ', flush=True)
            
            prompt = prompt_func(passage['text'])
            translation = call_llm(client, prompt)
            
            if translation:
                result['translations'][scenario_key] = translation
                print("OK")
            else:
                result['translations'][scenario_key] = "[TRANSLATION FAILED]"
                print("FAILED")
            
            # API延迟
            time.sleep(API_DELAY)
        
        results.append(result)
        
        # 定期保存（每5个段落）
        if (i + 1) % 5 == 0:
            save_results(results)
            print(f"  [Progress saved: {len(results)} passages]")
    
    # 最终保存
    save_results(results)
    
    print("\n" + "=" * 60)
    print("Translation Experiment Complete")
    print("=" * 60)
    print(f"Total passages: {len(results)}")
    print(f"Output file: {OUTPUT_FILE}")
    
    # 统计
    success_count = sum(1 for r in results 
                       for t in r['translations'].values() 
                       if t != "[TRANSLATION FAILED]")
    total_translations = len(results) * len(scenarios)
    print(f"Successful translations: {success_count}/{total_translations}")


def main():
    run_translation_experiment()


if __name__ == '__main__':
    main()
