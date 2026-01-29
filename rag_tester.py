#!/usr/bin/env python3
"""
RAG AI Agent 自動化測試腳本
===========================
此腳本用於評測 RAG 系統的檢索準確度與回答忠實度。

工作流程:
1. Data Extractor - 從 PostgreSQL 撈取真實資料 (Ground Truth)
2. Generator - 使用 GPT-4o 生成測試問題
3. Runner - 發送請求至 n8n Webhook
4. Judge - 使用 LLM-as-a-Judge 評分
"""

import os
import sys
import json
import random
import time
import argparse
import csv
from datetime import datetime
from typing import Optional, List
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import psycopg2
from psycopg2.extras import RealDictCursor
import requests
from openai import OpenAI
from dotenv import load_dotenv
from tqdm import tqdm

# 載入環境變數
load_dotenv()


# ============================================================
# 設定區
# ============================================================
class Config:
    """集中管理所有設定"""
    # PostgreSQL
    DB_HOST = os.getenv("DB_HOST", "localhost")
    DB_PORT = int(os.getenv("DB_PORT", "5433"))
    DB_NAME = os.getenv("DB_NAME", "n8n_embeddings")
    DB_USER = os.getenv("DB_USER", "n8n")
    DB_PASSWORD = os.getenv("DB_PASSWORD", "mysecretpassword")
    
    # OpenAI
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    
    # n8n Webhook
    N8N_WEBHOOK_URL = os.getenv("N8N_WEBHOOK_URL", "")
    
    # 測試參數
    TEST_SAMPLE_SIZE = int(os.getenv("TEST_SAMPLE_SIZE", "10"))
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH", "1000"))
    REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "60"))
    MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
    
    # 並發設定
    MAX_WORKERS = int(os.getenv("MAX_WORKERS", "5"))


# ============================================================
# 1. Data Extractor (資料撈取)
# ============================================================
class DataExtractor:
    """連線 PostgreSQL 並撈取測試資料"""
    
    def __init__(self):
        self.conn = None
        self.cursor = None
    
    def connect(self) -> bool:
        """建立資料庫連線"""
        try:
            self.conn = psycopg2.connect(
                host=Config.DB_HOST,
                port=Config.DB_PORT,
                dbname=Config.DB_NAME,
                user=Config.DB_USER,
                password=Config.DB_PASSWORD
            )
            self.cursor = self.conn.cursor(cursor_factory=RealDictCursor)
            print(f"✅ 成功連線到 PostgreSQL: {Config.DB_HOST}:{Config.DB_PORT}/{Config.DB_NAME}")
            return True
        except psycopg2.Error as e:
            print(f"❌ 資料庫連線失敗: {e}")
            return False
    
    def get_table_info(self) -> list:
        """取得資料表資訊"""
        try:
            self.cursor.execute("""
                SELECT table_name 
                FROM information_schema.tables 
                WHERE table_schema = 'public'
            """)
            tables = [row['table_name'] for row in self.cursor.fetchall()]
            print(f"📋 可用的資料表: {tables}")
            return tables
        except psycopg2.Error as e:
            print(f"❌ 無法取得資料表資訊: {e}")
            return []
    
    def get_column_info(self, table_name: str) -> list:
        """取得欄位結構"""
        try:
            self.cursor.execute("""
                SELECT column_name, data_type 
                FROM information_schema.columns 
                WHERE table_name = %s
                ORDER BY ordinal_position
            """, (table_name,))
            columns = self.cursor.fetchall()
            print(f"📊 資料表 '{table_name}' 欄位結構:")
            for col in columns:
                print(f"   - {col['column_name']}: {col['data_type']}")
            return columns
        except psycopg2.Error as e:
            print(f"❌ 無法取得欄位資訊: {e}")
            return []
    
    def fetch_random_samples(self, table_name: str = "documents", 
                              content_column: str = "content",
                              metadata_column: str = "metadata",
                              sample_size: int = None) -> list:
        """隨機撈取測試資料"""
        if sample_size is None:
            sample_size = Config.TEST_SAMPLE_SIZE
        
        try:
            # 先取得總筆數
            self.cursor.execute(f"SELECT COUNT(*) as count FROM {table_name}")
            total = self.cursor.fetchone()['count']
            print(f"📈 資料表總筆數: {total}")
            
            if total == 0:
                print("⚠️ 資料表為空，無法取得測試資料")
                return []
            
            # 隨機撈取資料
            self.cursor.execute(f"""
                SELECT id, {content_column}, {metadata_column}
                FROM {table_name}
                ORDER BY RANDOM()
                LIMIT %s
            """, (sample_size,))
            
            samples = []
            for row in self.cursor.fetchall():
                content = row.get(content_column, "")
                # 截取前 N 個字以免超過 Token 限制
                if len(content) > Config.MAX_CONTENT_LENGTH:
                    content = content[:Config.MAX_CONTENT_LENGTH] + "..."
                
                samples.append({
                    "id": row.get("id"),
                    "content": content,
                    "metadata": row.get(metadata_column, {}),
                    "original_length": len(row.get(content_column, ""))
                })
            
            print(f"✅ 成功撈取 {len(samples)} 筆測試資料")
            return samples
            
        except psycopg2.Error as e:
            print(f"❌ 撈取資料失敗: {e}")
            return []
    
    def close(self):
        """關閉連線"""
        if self.cursor:
            self.cursor.close()
        if self.conn:
            self.conn.close()
        print("🔌 資料庫連線已關閉")


# ============================================================
# 2. Generator (問題生成器)
# ============================================================
class QuestionGenerator:
    """使用 OpenAI 生成測試問題"""
    
    def __init__(self):
        if not Config.OPENAI_API_KEY:
            raise ValueError("❌ 請設定 OPENAI_API_KEY 環境變數")
        self.client = OpenAI(api_key=Config.OPENAI_API_KEY)
    
    def generate_question(self, content: str, metadata: dict = None) -> str:
        """根據內容生成一個相關問題"""
        
        metadata_hint = ""
        if metadata:
            if isinstance(metadata, dict):
                metadata_hint = f"\n來源資訊: {json.dumps(metadata, ensure_ascii=False)}"
            else:
                metadata_hint = f"\n來源資訊: {metadata}"
        
        prompt = f"""你是一個問題生成專家。請根據以下內容，生成一個具體且可以用該內容回答的問題。

【內容】
{content}
{metadata_hint}

【要求】
1. 問題必須能夠用上述內容來回答
2. 問題要具體明確，不能太籠統
3. 使用繁體中文
4. 只輸出問題本身，不需要額外說明

請生成問題:"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "你是一個專業的問題生成助手。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=200
            )
            question = response.choices[0].message.content.strip()
            return question
        except Exception as e:
            print(f"❌ 問題生成失敗: {e}")
            return None
    
    def generate_questions_batch(self, samples: list) -> list:
        """批次生成問題"""
        results = []
        total = len(samples)
        
        print(f"\n🔄 開始生成 {total} 個測試問題...")
        
        for i, sample in enumerate(samples, 1):
            print(f"   [{i}/{total}] 生成問題中...", end=" ")
            question = self.generate_question(
                sample["content"], 
                sample.get("metadata")
            )
            
            if question:
                sample["question"] = question
                results.append(sample)
                print(f"✅")
                print(f"      問題: {question[:50]}...")
            else:
                print(f"❌ 跳過")
            
            # 避免 Rate Limit
            time.sleep(0.5)
        
        print(f"\n✅ 成功生成 {len(results)} 個問題")
        return results


# ============================================================
# 3. Runner (執行測試)
# ============================================================
class TestRunner:
    """發送請求至 n8n Webhook 並取得回應"""
    
    def __init__(self):
        if not Config.N8N_WEBHOOK_URL:
            raise ValueError("❌ 請設定 N8N_WEBHOOK_URL 環境變數")
        self.webhook_url = Config.N8N_WEBHOOK_URL
    
    def send_query(self, query: str, language: str = "zh", student_info: str = "測試用戶") -> dict:
        """發送單一查詢請求 (含 Retry 機制)"""
        # n8n 會自動將 POST body 放在 $json.body
        # n8n 接收: {{ $json.body.chatInput }}, {{ $json.body.language }}, {{ $json.body.student_info }}
        payload = {
            "chatInput": query,
            "language": language,
            "student_info": student_info
        }
        
        headers = {
            "Content-Type": "application/json"
        }
        
        for attempt in range(1, Config.MAX_RETRIES + 1):
            try:
                print(f"      🔄 嘗試 {attempt}/{Config.MAX_RETRIES}...", end=" ")
                
                start_time = time.time()
                response = requests.post(
                    self.webhook_url,
                    json=payload,
                    headers=headers,
                    timeout=Config.REQUEST_TIMEOUT
                )
                elapsed_time = time.time() - start_time
                
                if response.status_code == 200:
                    response_text = response.text.strip()
                    
                    # 檢查是否為空回應
                    if not response_text:
                        print(f"⚠️ 空回應 (n8n 可能未設定 Respond to Webhook)")
                        if attempt < Config.MAX_RETRIES:
                            print(f"      ⏳ 等待 3 秒後重試...")
                            time.sleep(3)
                            continue
                        return {
                            "success": False,
                            "response": {"error": "空回應"},
                            "elapsed_time": elapsed_time,
                            "status_code": response.status_code
                        }
                    
                    # 嘗試解析 JSON，若失敗則將原始文字作為回應
                    try:
                        result = response.json()
                    except json.JSONDecodeError:
                        # n8n 可能回傳純文字
                        result = {"answer": response_text}
                    
                    print(f"✅ ({elapsed_time:.2f}s)")
                    return {
                        "success": True,
                        "response": result,
                        "elapsed_time": elapsed_time,
                        "status_code": response.status_code
                    }
                else:
                    print(f"⚠️ HTTP {response.status_code}")
                    # 印出回應內容以便除錯
                    if response.text:
                        print(f"      回應: {response.text[:200]}...")
                    
            except requests.exceptions.Timeout:
                print(f"⏰ 逾時")
            except requests.exceptions.RequestException as e:
                print(f"❌ 錯誤: {e}")
            
            if attempt < Config.MAX_RETRIES:
                print(f"      ⏳ 等待 3 秒後重試...")
                time.sleep(3)
        
        return {
            "success": False,
            "response": None,
            "elapsed_time": None,
            "status_code": None
        }
    
    def _process_single_test(self, case: dict) -> dict:
        """處理單一測試案例 (供並發使用)"""
        result = self.send_query(case["question"])
        case["n8n_response"] = result["response"]
        case["success"] = result["success"]
        case["elapsed_time"] = result["elapsed_time"]
        return case
    
    def run_tests(self, test_cases: list, use_concurrency: bool = True) -> list:
        """執行所有測試案例 (支援並發)"""
        total = len(test_cases)
        
        print(f"\n🚀 開始執行 {total} 個測試...")
        print(f"   Webhook: {self.webhook_url}")
        print(f"   模式: {'並發 (Workers: ' + str(Config.MAX_WORKERS) + ')' if use_concurrency else '循序'}")
        
        if use_concurrency:
            # 並發模式
            results = []
            with ThreadPoolExecutor(max_workers=Config.MAX_WORKERS) as executor:
                futures = {executor.submit(self._process_single_test, case): case 
                          for case in test_cases}
                
                with tqdm(total=total, desc="   測試進度", unit="題") as pbar:
                    for future in as_completed(futures):
                        try:
                            result = future.result()
                            results.append(result)
                        except Exception as e:
                            case = futures[future]
                            case["n8n_response"] = None
                            case["success"] = False
                            case["elapsed_time"] = None
                            case["error"] = str(e)
                            results.append(case)
                        pbar.update(1)
        else:
            # 循序模式 (舊版)
            results = []
            for case in tqdm(test_cases, desc="   測試進度", unit="題"):
                result = self.send_query(case["question"])
                case["n8n_response"] = result["response"]
                case["success"] = result["success"]
                case["elapsed_time"] = result["elapsed_time"]
                results.append(case)
                time.sleep(2)  # 循序模式需間隔
        
        success_count = sum(1 for r in results if r["success"])
        print(f"\n✅ 測試完成: {success_count}/{total} 成功")
        
        return results


# ============================================================
# 4. Judge (LLM 評分)
# ============================================================
class LLMJudge:
    """使用 LLM 評估 RAG 回答品質"""
    
    def __init__(self):
        if not Config.OPENAI_API_KEY:
            raise ValueError("❌ 請設定 OPENAI_API_KEY 環境變數")
        self.client = OpenAI(api_key=Config.OPENAI_API_KEY)
    
    @staticmethod
    def classify_error(retrieval_score: int, faithfulness_score: int) -> str:
        """根據分數自動分類錯誤類型"""
        if retrieval_score >= 4 and faithfulness_score >= 4:
            return "成功"
        elif retrieval_score <= 2:
            return "檢索失敗"
        elif faithfulness_score <= 2:
            return "幻覺/虛構"
        elif retrieval_score == 3 or faithfulness_score == 3:
            return "部分正確"
        else:
            return "其他"
    
    def evaluate(self, ground_truth: str, question: str, 
                 rag_response: dict) -> dict:
        """評估單一回答 (含語言正確性)"""
        
        # 解析 n8n 回應 (根據實際格式調整)
        if isinstance(rag_response, dict):
            answer = rag_response.get("answer", rag_response.get("response", str(rag_response)))
            # 嘗試從列表中取得
            if isinstance(rag_response, list) and len(rag_response) > 0:
                first_item = rag_response[0]
                if isinstance(first_item, dict):
                    answer = first_item.get("output", first_item.get("answer", str(first_item)))
        else:
            answer = str(rag_response) if rag_response else "無回應"
        
        prompt = f"""你是一個 RAG 系統評估專家。請根據以下資訊評估 RAG 系統的表現。

【原始資料 (Ground Truth)】
{ground_truth}

【測試問題】
{question}

【RAG 系統回答】
{answer}

請評估以下三個指標:

1. **retrieval_accuracy (檢索準確度)** (1-5分): 
   **核心原則**: 評分重點在於「檢索到的內容是否足以正確回答使用者的問題」，而不是「是否包含了 Ground Truth 中的每一個字」。
   如果 Ground Truth 包含一些與問題無關的雜訊（如頁碼、無關條款），而 RAG 沒抓到這些雜訊，**不應扣分**。
   
   - 5分 (Perfect): 檢索內容包含回答問題所需的**所有關鍵資訊**。即使漏掉了 Ground Truth 中與問題無關的次要資訊，仍應給 5 分。
   - 4分 (Good): 包含回答問題所需的大部分關鍵資訊，但漏掉了一點點可能有用的上下文。
   - 3分 (Fair): 包含部分關鍵資訊，勉強能回答問題，但答案可能不夠精確。
   - 2分 (Poor): 遺漏了回答問題所需的關鍵事實，導致無法回答或回答錯誤。
   - 1分 (Bad): 完全沒有檢索到相關內容。

2. **answer_faithfulness (回答忠實度)** (1-5分): 回答是否忠於原始資料，沒有虛構或扭曲資訊？
   - 5分: 完全忠於原文，沒有任何虛構
   - 4分: 大致忠實，只有微小偏差
   - 3分: 部分忠實，有些資訊可能不準確
   - 2分: 有明顯的虛構或錯誤資訊
   - 1分: 大量虛構或與原文矛盾

3. **language_correctness (語言正確性)**: 回答的語法是否通順、用詞是否恰當？
   - "Pass": 語法通順，表達清楚
   - "Fail": 語法有明顯錯誤或表達不清

請以 JSON 格式輸出:
{{
    "retrieval_accuracy": <1-5>,
    "answer_faithfulness": <1-5>,
    "language_correctness": "<Pass/Fail>",
    "retrieval_reason": "<繁體中文簡短說明>",
    "faithfulness_reason": "<繁體中文簡短說明>",
    "language_reason": "<繁體中文簡短說明>"
}}"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "你是一個專業的 RAG 系統評估專家。請嚴格按照 JSON 格式輸出評估結果，所有說明請使用繁體中文。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=600
            )
            
            result_text = response.choices[0].message.content.strip()
            
            # 嘗試解析 JSON
            # 移除可能的 markdown 程式碼區塊
            if "```json" in result_text:
                result_text = result_text.split("```json")[1].split("```")[0]
            elif "```" in result_text:
                result_text = result_text.split("```")[1].split("```")[0]
            
            result = json.loads(result_text.strip())
            
            # 添加錯誤分類
            result["error_category"] = self.classify_error(
                result.get("retrieval_accuracy", 0),
                result.get("answer_faithfulness", 0)
            )
            
            # 保存原始回答
            result["raw_answer"] = answer
            
            return result
            
        except json.JSONDecodeError as e:
            print(f"      ⚠️ JSON 解析失敗: {e}")
            return {
                "retrieval_accuracy": 0,
                "answer_faithfulness": 0,
                "language_correctness": "Fail",
                "retrieval_reason": "評估失敗",
                "faithfulness_reason": "JSON 解析錯誤",
                "language_reason": "無法評估",
                "error_category": "評估錯誤",
                "raw_answer": answer if 'answer' in dir() else "無回應"
            }
        except Exception as e:
            print(f"      ❌ 評估失敗: {e}")
            return {
                "retrieval_accuracy": 0,
                "answer_faithfulness": 0,
                "language_correctness": "Fail",
                "retrieval_reason": "評估失敗",
                "faithfulness_reason": str(e),
                "language_reason": "無法評估",
                "error_category": "評估錯誤",
                "raw_answer": ""
            }
    
    def evaluate_batch(self, test_results: list) -> list:
        """批次評估所有結果"""
        evaluated = []
        total = len(test_results)
        
        print(f"\n⚖️ 開始評估 {total} 個回答...")
        
        for i, result in enumerate(test_results, 1):
            print(f"   [{i}/{total}] 評估中...", end=" ")
            
            if not result["success"]:
                print("⏭️ 跳過 (請求失敗)")
                result["evaluation"] = {
                    "retrieval_accuracy": 0,
                    "answer_faithfulness": 0,
                    "language_correctness": "Fail",
                    "retrieval_reason": "n8n 請求失敗",
                    "faithfulness_reason": "無法評估",
                    "language_reason": "無法評估",
                    "error_category": "請求失敗",
                    "raw_answer": ""
                }
            else:
                evaluation = self.evaluate(
                    result["content"],
                    result["question"],
                    result["n8n_response"]
                )
                result["evaluation"] = evaluation
                err_cat = evaluation.get('error_category', 'N/A')
                lang = evaluation.get('language_correctness', 'N/A')
                print(f"✅ 檢索: {evaluation['retrieval_accuracy']}/5, 忠實度: {evaluation['answer_faithfulness']}/5, 語言: {lang}, 分類: {err_cat}")
            
            evaluated.append(result)
            time.sleep(0.5)
        
        return evaluated


# ============================================================
# 報告生成
# ============================================================
class ReportGenerator:
    """生成測試報告"""
    
    @staticmethod
    def generate_report(results: list, experiment_name: str = "unnamed") -> dict:
        """生成統計報告"""
        
        total = len(results)
        success_count = sum(1 for r in results if r.get("success", False))
        
        # 計算平均分數
        retrieval_scores = [r["evaluation"]["retrieval_accuracy"] 
                          for r in results if r.get("evaluation")]
        faithfulness_scores = [r["evaluation"]["answer_faithfulness"] 
                              for r in results if r.get("evaluation")]
        
        avg_retrieval = sum(retrieval_scores) / len(retrieval_scores) if retrieval_scores else 0
        avg_faithfulness = sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 0
        
        # 計算 Pass Rate (分數 > 3 的比例)
        retrieval_pass = sum(1 for s in retrieval_scores if s > 3) / len(retrieval_scores) if retrieval_scores else 0
        faithfulness_pass = sum(1 for s in faithfulness_scores if s > 3) / len(faithfulness_scores) if faithfulness_scores else 0
        
        # 計算語言正確性通過率
        lang_results = [r["evaluation"].get("language_correctness", "N/A") 
                       for r in results if r.get("evaluation")]
        lang_pass = sum(1 for l in lang_results if l == "Pass") / len(lang_results) if lang_results else 0
        
        # 計算平均回應時間
        elapsed_times = [r["elapsed_time"] for r in results if r.get("elapsed_time")]
        avg_time = sum(elapsed_times) / len(elapsed_times) if elapsed_times else 0
        
        # 錯誤分類統計
        error_categories = {}
        for r in results:
            if r.get("evaluation"):
                cat = r["evaluation"].get("error_category", "未分類")
                error_categories[cat] = error_categories.get(cat, 0) + 1
        
        report = {
            "_meta": {
                "title": f"實驗報告: {experiment_name}",
                "description": f"RAG AI Agent 自動化評測報告",
                "date": datetime.now().strftime("%Y-%m-%d"),
                "dataset": "詳見 experiment_log.csv",
                "key_findings": [
                    f"平均檢索準確度: {round(avg_retrieval, 2)}/5 (通過率 {retrieval_pass*100:.1f}%)",
                    f"平均忠實度: {round(avg_faithfulness, 2)}/5 (通過率 {faithfulness_pass*100:.1f}%)",
                    f"主要錯誤: {max(error_categories, key=error_categories.get) if error_categories else 'N/A'}"
                ]
            },
            "experiment_name": experiment_name,
            "timestamp": datetime.now().isoformat(),
            "summary": {
                "total_tests": total,
                "successful_requests": success_count,
                "success_rate": f"{(success_count/total)*100:.1f}%" if total > 0 else "0%",
                "avg_retrieval_accuracy": round(avg_retrieval, 2),
                "avg_answer_faithfulness": round(avg_faithfulness, 2),
                "retrieval_pass_rate": f"{retrieval_pass*100:.1f}%",
                "faithfulness_pass_rate": f"{faithfulness_pass*100:.1f}%",
                "language_pass_rate": f"{lang_pass*100:.1f}%",
                "avg_response_time": f"{avg_time:.2f}s"
            },
            "error_analysis": error_categories,
            "details": results
        }
        
        return report
    
    @staticmethod
    def print_report(report: dict):
        """印出格式化報告"""
        
        print("\n" + "=" * 60)
        print("📊 RAG 測試報告")
        print("=" * 60)
        
        summary = report["summary"]
        print(f"\n🏷️  實驗名稱: {report.get('experiment_name', 'unnamed')}")
        print(f"📅 測試時間: {report['timestamp']}")
        print(f"\n📈 總覽:")
        print(f"   • 測試數量: {summary['total_tests']}")
        print(f"   • 成功請求: {summary['successful_requests']}")
        print(f"   • 成功率: {summary['success_rate']}")
        print(f"   • 平均回應時間: {summary['avg_response_time']}")
        
        print(f"\n⭐ 評分結果:")
        print(f"   • 平均檢索準確度: {summary['avg_retrieval_accuracy']}/5 (Pass Rate: {summary.get('retrieval_pass_rate', 'N/A')})")
        print(f"   • 平均回答忠實度: {summary['avg_answer_faithfulness']}/5 (Pass Rate: {summary.get('faithfulness_pass_rate', 'N/A')})")
        print(f"   • 語言正確性: {summary.get('language_pass_rate', 'N/A')}")
        
        # 錯誤分類統計
        error_analysis = report.get("error_analysis", {})
        if error_analysis:
            print(f"\n🔍 錯誤分類統計:")
            print("-" * 40)
            for category, count in sorted(error_analysis.items(), key=lambda x: -x[1]):
                percentage = (count / summary['total_tests']) * 100
                bar = "█" * int(percentage / 5)
                print(f"   {category}: {count} 題 ({percentage:.1f}%) {bar}")
        
        # 詳細結果表格 (只顯示前 10 筆)
        print(f"\n📋 詳細結果 (顯示前 10 筆):")
        print("-" * 60)
        
        for i, result in enumerate(report["details"][:10], 1):
            eval_data = result.get("evaluation", {})
            print(f"\n[{i}] 問題: {result['question'][:50]}...")
            print(f"    狀態: {'✅ 成功' if result.get('success') else '❌ 失敗'}")
            if result.get("success"):
                print(f"    檢索: {eval_data.get('retrieval_accuracy', 'N/A')}/5 | 忠實: {eval_data.get('answer_faithfulness', 'N/A')}/5 | 語言: {eval_data.get('language_correctness', 'N/A')}")
                print(f"    分類: {eval_data.get('error_category', 'N/A')}")
        
        if len(report["details"]) > 10:
            print(f"\n   ... 還有 {len(report['details']) - 10} 筆結果，請查看詳細報告檔案")
        
        print("\n" + "=" * 60)
    
    @staticmethod
    def _get_next_version(prefix: str, extension: str) -> str:
        """取得下一個版本號碼"""
        import glob
        existing = glob.glob(f"{prefix}_v*.{extension}")
        if not existing:
            return "v1"
        
        versions = []
        for f in existing:
            try:
                # 從檔名提取版本號: prefix_v1.ext -> 1
                v = int(f.replace(prefix + "_v", "").replace(f".{extension}", "").split("_")[0])
                versions.append(v)
            except:
                pass
        
        return f"v{max(versions) + 1}" if versions else "v1"
    
    @staticmethod
    def save_report(report: dict, experiment_name: str = None):
        """儲存報告至 JSON 檔案 (使用版本號碼)"""
        if experiment_name:
            prefix = f"report_{experiment_name}"
            version = ReportGenerator._get_next_version(prefix, "json")
            filename = f"{prefix}_{version}.json"
        else:
            version = ReportGenerator._get_next_version("report", "json")
            filename = f"report_{version}.json"
        
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 報告已儲存至: {filename}")
        return filename
    
    @staticmethod
    def save_detailed_csv(results: list, experiment_name: str = "unnamed"):
        """儲存詳細結果至 CSV (使用版本號碼)"""
        prefix = f"results_{experiment_name}"
        version = ReportGenerator._get_next_version(prefix, "csv")
        filename = f"{prefix}_{version}.csv"
        
        with open(filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            # 寫入標題
            writer.writerow([
                "序號",
                "對話內容 (問題)",
                "預期結果 (Ground Truth)",
                "實際結果 (n8n 回答)",
                "檢索準確度 (1-5)",
                "忠實度 (1-5)",
                "語言正確性",
                "錯誤分類",
                "檢索說明",
                "忠實說明",
                "回應時間 (秒)"
            ])
            
            for i, result in enumerate(results, 1):
                eval_data = result.get("evaluation", {})
                
                # 取得 n8n 回答
                n8n_response = result.get("n8n_response", {})
                if isinstance(n8n_response, list) and len(n8n_response) > 0:
                    answer = n8n_response[0].get("output", str(n8n_response))
                elif isinstance(n8n_response, dict):
                    answer = n8n_response.get("output", n8n_response.get("answer", str(n8n_response)))
                else:
                    answer = str(n8n_response) if n8n_response else "無回應"
                
                writer.writerow([
                    i,
                    result.get("question", ""),
                    result.get("content", "")[:500],  # 截取避免太長
                    answer[:500] if answer else "",
                    eval_data.get("retrieval_accuracy", 0),
                    eval_data.get("answer_faithfulness", 0),
                    eval_data.get("language_correctness", "N/A"),
                    eval_data.get("error_category", "未分類"),
                    eval_data.get("retrieval_reason", ""),
                    eval_data.get("faithfulness_reason", ""),
                    f"{result.get('elapsed_time', 0):.2f}" if result.get('elapsed_time') else "N/A"
                ])
        
        print(f"📝 詳細結果已儲存至: {filename}")
        return filename
    
    @staticmethod
    def append_to_experiment_log(report: dict, log_file: str = "experiment_log.csv"):
        """將實驗結果追加到總表"""
        summary = report["summary"]
        experiment_name = report.get("experiment_name", "unnamed")
        timestamp = report["timestamp"][:10]  # 只取日期部分
        
        # 產生實驗 ID
        if os.path.exists(log_file):
            with open(log_file, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                rows = list(reader)
                exp_id = f"exp_{len(rows):03d}"
        else:
            exp_id = "exp_001"
        
        row = [
            exp_id,
            timestamp,
            experiment_name,
            summary["avg_retrieval_accuracy"],
            summary["avg_answer_faithfulness"],
            summary.get("retrieval_pass_rate", "N/A"),
            summary.get("faithfulness_pass_rate", "N/A"),
            summary.get("language_pass_rate", "N/A"),  # 新增語言正確性
            summary["avg_response_time"],
            summary["success_rate"],
            ""  # Note 欄位留空
        ]
        
        # 檢查檔案是否存在，若不存在則寫入標題
        file_exists = os.path.exists(log_file)
        with open(log_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "Experiment ID", "Date", "Method", 
                    "Avg Retrieval Score", "Avg Faithfulness",
                    "Retrieval Pass Rate", "Faithfulness Pass Rate",
                    "Language Pass Rate",  # 新增欄位
                    "Avg Response Time", "Success Rate", "Note"
                ])
            writer.writerow(row)
        
        print(f"📝 已記錄到實驗總表: {log_file} (ID: {exp_id})")


# ============================================================
# 黃金數據集管理
# ============================================================
class DatasetManager:
    """管理黃金數據集 (Golden Dataset) 的生成與載入"""
    
    @staticmethod
    def generate_golden_dataset(
        extractor: DataExtractor,
        generator: QuestionGenerator,
        output_file: str = "golden_dataset.json",
        sample_size: int = 200
    ) -> dict:
        """
        生成黃金數據集
        
        Args:
            extractor: 資料提取器
            generator: 問題生成器
            output_file: 輸出檔案路徑
            sample_size: 題目數量
        
        Returns:
            dict: 黃金數據集
        """
        print(f"\n🏆 開始生成黃金數據集 ({sample_size} 題)...")
        print("-" * 60)
        
        # 連線資料庫
        if not extractor.connect():
            raise Exception("無法連線資料庫")
        
        # 撈取資料
        tables = extractor.get_table_info()
        if "langchain_pg_embedding" in tables:
            samples = extractor.fetch_random_samples(
                table_name="langchain_pg_embedding",
                content_column="document",
                metadata_column="cmetadata",
                sample_size=sample_size
            )
        else:
            raise Exception("找不到 langchain_pg_embedding 資料表")
        
        extractor.close()
        
        if not samples:
            raise Exception("無法取得資料樣本")
        
        # 生成問題
        print(f"\n📝 根據 {len(samples)} 個文件生成問題...")
        test_cases = generator.generate_questions_batch(samples)
        
        if not test_cases:
            raise Exception("無法生成測試問題")
        
        # 組成黃金數據集
        golden_dataset = {
            "metadata": {
                "created_at": datetime.now().isoformat(),
                "total_questions": len(test_cases),
                "description": "RAG AI Agent 黃金數據集 - 用於對照實驗"
            },
            "test_cases": []
        }
        
        for i, tc in enumerate(test_cases, 1):
            golden_dataset["test_cases"].append({
                "id": i,
                "question": tc["question"],
                "ground_truth": tc["content"],
                "source": tc.get("metadata", {}),
                "language": tc.get("language", "繁體中文"),
                "student_info": tc.get("student_info", "")
            })
        
        # 儲存
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(golden_dataset, f, ensure_ascii=False, indent=2)
        
        print(f"\n✅ 黃金數據集已生成: {output_file}")
        print(f"   • 總題數: {len(test_cases)}")
        print(f"   • 建立時間: {golden_dataset['metadata']['created_at']}")
        
        return golden_dataset
    
    @staticmethod
    def load_golden_dataset(file_path: str) -> list:
        """
        載入黃金數據集
        
        Args:
            file_path: 數據集檔案路徑
        
        Returns:
            list: test_cases 列表
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"找不到數據集檔案: {file_path}")
        
        with open(file_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)
        
        print(f"\n📂 已載入黃金數據集: {file_path}")
        print(f"   • 總題數: {dataset['metadata']['total_questions']}")
        print(f"   • 建立時間: {dataset['metadata']['created_at']}")
        
        # 轉換格式以符合 TestRunner 需求
        test_cases = []
        for tc in dataset["test_cases"]:
            test_cases.append({
                "question": tc["question"],
                "content": tc["ground_truth"],
                "metadata": tc.get("source", {}),
                "language": tc.get("language", "繁體中文"),
                "student_info": tc.get("student_info", "")
            })
        
        return test_cases
        
        print(f"📝 已記錄到實驗總表: {log_file} (ID: {exp_id})")


# ============================================================
# CLI 參數解析
# ============================================================
def parse_args():
    """解析命令列參數"""
    parser = argparse.ArgumentParser(
        description="RAG AI Agent 自動化測試工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
範例:
  python rag_tester.py --name "baseline_v1"
  python rag_tester.py --name "hybrid_search" --samples 20
  python rag_tester.py --generate-dataset --samples 200
  python rag_tester.py --name "test_v2" --use-dataset golden_dataset.json
        """
    )
    
    parser.add_argument(
        "--name", "-n",
        type=str,
        default="unnamed",
        help="實驗名稱 (用於報告檔名和實驗總表)"
    )
    
    parser.add_argument(
        "--samples", "-s",
        type=int,
        default=None,
        help=f"測試樣本數量 (預設: {Config.TEST_SAMPLE_SIZE})"
    )
    
    parser.add_argument(
        "--workers", "-w",
        type=int,
        default=None,
        help=f"並發 Worker 數量 (預設: {Config.MAX_WORKERS})"
    )
    
    parser.add_argument(
        "--no-concurrency",
        action="store_true",
        help="停用並發模式，改用循序執行"
    )
    
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="不記錄到實驗總表"
    )
    
    # === 新增: Dataset 模式 ===
    parser.add_argument(
        "--generate-dataset",
        action="store_true",
        help="生成黃金數據集 (不執行測試，只產生問題)"
    )
    
    parser.add_argument(
        "--use-dataset",
        type=str,
        default=None,
        help="使用指定的黃金數據集進行測試 (例如: golden_dataset.json)"
    )
    
    parser.add_argument(
        "--dataset-output",
        type=str,
        default="golden_dataset.json",
        help="黃金數據集輸出檔名 (預設: golden_dataset.json)"
    )
    
    return parser.parse_args()


# ============================================================
# 主程式
# ============================================================
def main():
    """主執行流程"""
    
    # 解析 CLI 參數
    args = parse_args()
    
    # 更新設定
    if args.samples:
        Config.TEST_SAMPLE_SIZE = args.samples
    if args.workers:
        Config.MAX_WORKERS = args.workers
    
    experiment_name = args.name
    use_concurrency = not args.no_concurrency
    
    print("\n" + "=" * 60)
    print("🧪 RAG AI Agent 自動化測試工具")
    print("=" * 60)
    print(f"📝 實驗名稱: {experiment_name}")
    print(f"📊 測試樣本: {Config.TEST_SAMPLE_SIZE}")
    print(f"⚡ 並發模式: {'啟用 (Workers: ' + str(Config.MAX_WORKERS) + ')' if use_concurrency else '停用'}")
    
    # 顯示運行模式
    if args.generate_dataset:
        print(f"🎯 運行模式: 生成黃金數據集")
        print(f"📁 輸出檔案: {args.dataset_output}")
    elif args.use_dataset:
        print(f"🎯 運行模式: 使用黃金數據集")
        print(f"📂 數據集: {args.use_dataset}")
    else:
        print(f"🎯 運行模式: 一般測試 (即時生成問題)")
    
    # 檢查必要設定
    if not Config.OPENAI_API_KEY:
        print("❌ 錯誤: 請在 .env 設定 OPENAI_API_KEY")
        sys.exit(1)
    
    if not args.generate_dataset and not Config.N8N_WEBHOOK_URL:
        print("❌ 錯誤: 請在 .env 設定 N8N_WEBHOOK_URL")
        sys.exit(1)
    
    try:
        # ========================================
        # 模式 A: 生成黃金數據集
        # ========================================
        if args.generate_dataset:
            print("\n📌 生成黃金數據集模式")
            print("-" * 40)
            
            extractor = DataExtractor()
            generator = QuestionGenerator()
            
            DatasetManager.generate_golden_dataset(
                extractor=extractor,
                generator=generator,
                output_file=args.dataset_output,
                sample_size=Config.TEST_SAMPLE_SIZE
            )
            
            print("\n🎉 黃金數據集生成完成！")
            print(f"   下次使用: python rag_tester.py --use-dataset {args.dataset_output} --name <實驗名稱>")
            return
        
        # ========================================
        # 模式 B: 使用黃金數據集
        # ========================================
        if args.use_dataset:
            print("\n📌 Step 1: 載入黃金數據集")
            print("-" * 40)
            
            test_cases = DatasetManager.load_golden_dataset(args.use_dataset)
            
            # 如果指定了樣本數量，只取前 N 筆
            if args.samples and args.samples < len(test_cases):
                test_cases = test_cases[:args.samples]
                print(f"   • 限制使用: {args.samples} 題")
        
        # ========================================
        # 模式 C: 一般測試 (即時生成問題)
        # ========================================
        else:
            # Step 1: 連線資料庫並撈取資料
            print("\n📌 Step 1: 資料撈取")
            print("-" * 40)
            
            extractor = DataExtractor()
            if not extractor.connect():
                sys.exit(1)
            
            # 顯示資料表資訊
            tables = extractor.get_table_info()
            
            # 優先使用 langchain_pg_embedding 資料表 (含實際資料)
            if "langchain_pg_embedding" in tables:
                extractor.get_column_info("langchain_pg_embedding")
                samples = extractor.fetch_random_samples(
                    table_name="langchain_pg_embedding",
                    content_column="document",
                    metadata_column="cmetadata"
                )
            elif "documents" in tables:
                extractor.get_column_info("documents")
                samples = extractor.fetch_random_samples("documents")
            else:
                # 使用第一個資料表
                if tables:
                    print(f"⚠️ 找不到預設資料表，使用 '{tables[0]}'")
                    extractor.get_column_info(tables[0])
                    samples = extractor.fetch_random_samples(tables[0])
                else:
                    print("❌ 資料庫中沒有任何資料表")
                    sys.exit(1)
            
            extractor.close()
            
            if not samples:
                print("❌ 無法取得測試資料")
                sys.exit(1)
            
            # Step 2: 生成問題
            print("\n📌 Step 2: 問題生成")
            print("-" * 40)
            
            generator = QuestionGenerator()
            test_cases = generator.generate_questions_batch(samples)
            
            if not test_cases:
                print("❌ 無法生成測試問題")
                sys.exit(1)
        
        # ========================================
        # 共同步驟: 執行測試與評估
        # ========================================
        
        # Step 3: 執行測試
        step_num = 2 if args.use_dataset else 3
        print(f"\n📌 Step {step_num}: 執行測試")
        print("-" * 40)
        
        runner = TestRunner()
        test_results = runner.run_tests(test_cases, use_concurrency=use_concurrency)
        
        # Step 4: 評估結果
        step_num += 1
        print(f"\n📌 Step {step_num}: 評估結果")
        print("-" * 40)
        
        judge = LLMJudge()
        evaluated_results = judge.evaluate_batch(test_results)
        
        # Step 5: 生成報告
        step_num += 1
        print(f"\n📌 Step {step_num}: 生成報告")
        print("-" * 40)
        
        report = ReportGenerator.generate_report(evaluated_results, experiment_name)
        ReportGenerator.print_report(report)
        ReportGenerator.save_report(report, experiment_name)
        
        # 儲存詳細 CSV
        ReportGenerator.save_detailed_csv(evaluated_results, experiment_name)
        
        # 記錄到實驗總表
        if not args.no_log:
            ReportGenerator.append_to_experiment_log(report)
        
        print("\n🎉 測試完成！")
        
    except KeyboardInterrupt:
        print("\n\n⚠️ 使用者中斷測試")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ 發生錯誤: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
