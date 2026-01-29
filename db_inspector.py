#!/usr/bin/env python3
"""
資料庫檢視工具
==============
用於檢查 PostgreSQL 資料庫結構與內容，幫助設定測試參數。
"""

import os
import json
import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv

load_dotenv()


def inspect_database():
    """檢視資料庫結構"""
    
    # 連線參數
    db_config = {
        "host": os.getenv("DB_HOST", "localhost"),
        "port": int(os.getenv("DB_PORT", "5433")),
        "dbname": os.getenv("DB_NAME", "n8n_embeddings"),
        "user": os.getenv("DB_USER", "n8n"),
        "password": os.getenv("DB_PASSWORD", "mysecretpassword")
    }
    
    print("=" * 60)
    print("🔍 PostgreSQL 資料庫檢視工具")
    print("=" * 60)
    print(f"\n連線資訊:")
    print(f"  Host: {db_config['host']}:{db_config['port']}")
    print(f"  Database: {db_config['dbname']}")
    print(f"  User: {db_config['user']}")
    
    try:
        conn = psycopg2.connect(**db_config)
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        print("\n✅ 連線成功!")
        
        # 1. 列出所有資料表
        print("\n" + "-" * 40)
        print("📋 資料表列表:")
        print("-" * 40)
        
        cursor.execute("""
            SELECT table_name, 
                   pg_size_pretty(pg_total_relation_size(quote_ident(table_name))) as size
            FROM information_schema.tables 
            WHERE table_schema = 'public'
            ORDER BY table_name
        """)
        
        tables = cursor.fetchall()
        for table in tables:
            print(f"  • {table['table_name']} ({table['size']})")
        
        # 2. 檢視每個資料表的結構
        for table in tables:
            table_name = table['table_name']
            print(f"\n" + "-" * 40)
            print(f"📊 資料表: {table_name}")
            print("-" * 40)
            
            # 欄位資訊
            cursor.execute("""
                SELECT column_name, data_type, character_maximum_length,
                       is_nullable
                FROM information_schema.columns 
                WHERE table_name = %s
                ORDER BY ordinal_position
            """, (table_name,))
            
            columns = cursor.fetchall()
            print("\n欄位結構:")
            for col in columns:
                nullable = "NULL" if col['is_nullable'] == 'YES' else "NOT NULL"
                max_len = f"({col['character_maximum_length']})" if col['character_maximum_length'] else ""
                print(f"  • {col['column_name']}: {col['data_type']}{max_len} [{nullable}]")
            
            # 筆數統計
            cursor.execute(f"SELECT COUNT(*) as count FROM {table_name}")
            count = cursor.fetchone()['count']
            print(f"\n總筆數: {count}")
            
            # 顯示範例資料
            if count > 0:
                cursor.execute(f"SELECT * FROM {table_name} LIMIT 2")
                samples = cursor.fetchall()
                print("\n範例資料 (前 2 筆):")
                for i, sample in enumerate(samples, 1):
                    print(f"\n  [{i}]")
                    for key, value in sample.items():
                        # 截斷過長的值
                        if isinstance(value, str) and len(value) > 100:
                            value = value[:100] + "..."
                        elif isinstance(value, (list, dict)):
                            value = json.dumps(value, ensure_ascii=False)[:100] + "..."
                        print(f"    {key}: {value}")
        
        cursor.close()
        conn.close()
        print("\n" + "=" * 60)
        print("✅ 檢視完成")
        
    except psycopg2.Error as e:
        print(f"\n❌ 連線失敗: {e}")
        print("\n可能原因:")
        print("  1. Docker 容器未啟動 (docker-compose up -d)")
        print("  2. 連線參數錯誤 (請檢查 .env 設定)")
        print("  3. 資料庫不存在")


if __name__ == "__main__":
    inspect_database()
