"""测试Redis标签包含逻辑"""
from idlelib import query

from knowledge.utils.redis_vector_cache_util import create_redis_cache

print("=" * 80)
print("Redis标签包含逻辑测试")
print("=" * 80)

# 创建缓存实例（会自动重建索引）
cache = create_redis_cache()

query_text = "RS-12 数字万用表如何测量直流电压？"
answer = """
使用RS PRO RS-12数字万用表测量直流电压的步骤如下：

1. **表笔连接**：将黑色表笔插入"COM"端口，红色表笔插入"VΩ"（或"V-"）端口。  
2. **量程选择**：将功能选择转盘旋至直流电压档（标有"V-"），若不确定被测电压范围，应先选择最大量程（如1000V），再根据读数逐步下调至合适量程。  
3. **测量连接**：将红表笔接触被测电路的正极，黑表笔接触负极，确保表笔并联在待测元件两端。  
4. **读取数值**：观察LCD液晶显示屏上的读数。若显示"1."或"OL"，表示超量程，需切换到更高量程重新测量；若数值前出现"-"，说明表笔极性接反，红表笔实际接的是负极。  
5. **注意事项**：  
   - 该万用表具备自动极性识别功能，可显示负极符号（"-"）。  
   - 当电池电压不足时，会显示"BAT"符号，提示需更换电池。  
   - 测量时应确保环境温度在0°C～50°C范围内，湿度低于70%（操作）或80%（储存），且在室内使用，最高海拔不超过2000米。

【图片】
<https://example.com/rs-pro-rs-12-panel.jpg>
"""

tag = ["RS PRO RS-12 数字万用表"]



# 正式查询
print("\n  正式查询（使用 search_with_tags）:")
results = cache.search_with_tags(query=query_text, top_k=1, filter_tags=tag)
print(f"查询结果数量: {len(results)}")
if len(results) == 0:
    print("  ✗ 未找到结果")

    # 调试：尝试不带标签过滤的查询
    print("\n  调试：尝试不带标签过滤的查询")
    all_results = cache.search(query=query_text, top_k=3)
    print(f"  不带标签过滤的结果数量: {len(all_results)}")
    for r in all_results:
        print(f"    Q: {r['question'][:50]}... | Sim: {r['similarity']:.4f}")
else:
    for r in results:
        print(f"  ✓ Q: {r['question']}")
        print(f"    Tags: {r['tag']}")
        print(f"    Similarity: {r['similarity']:.4f}")
        has_tag = "RS PRO RS-12 数字万用表" in r['tag']
        print(f"    验证: 包含目标标签 = {has_tag}")

print("\n步骤4：测试不带空格的标签查询（对比）")
print("-" * 80)
simple_tag = ["数字万用表"]
results2 = cache.search_with_tags(query=query_text, top_k=1, filter_tags=simple_tag)
print(f"查询: '{query_text}'")
print(f"过滤标签: {simple_tag} (不含空格)")
print(f"查询结果数量: {len(results2)}")
if len(results2) == 0:
    print("  ✗ 未找到结果")
else:
    for r in results2:
        print(f"  ✓ Q: {r['question']}")
        print(f"    Tags: {r['tag']}")
        print(f"    Similarity: {r['similarity']:.4f}")

print("\n" + "=" * 80)
print("测试完成！")
print("=" * 80)

