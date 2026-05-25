"""测试Redis标签包含逻辑"""
from knowledge.utils.redis_vector_cache_util import create_redis_cache

print("=" * 80)
print("Redis标签包含逻辑测试")
print("=" * 80)

# 创建缓存实例（会自动重建索引）
cache = create_redis_cache()

print("\n步骤1：清空数据")
print("-" * 80)
cleared = cache.clear_all_data()
print(f"已清空 {cleared} 条数据")

print("\n步骤2：添加测试数据")
print("-" * 80)
cache.add_qa("怎么退货？", "请在订单页面申请售后。", tag="tenant_A")
print("✓ 添加: tag='tenant_A'")

cache.add_qa("如何测量电压？", "使用万用表选择电压档。", tag=["tenant_A", "tenant_B", "vip"])
print("✓ 添加: tag=['tenant_A', 'tenant_B', 'vip']")

cache.add_qa("万用表怎么用？", "首先选择测量模式。", tag=["electronics", "tools"])
print("✓ 添加: tag=['electronics', 'tools']")

cache.add_qa("电阻怎么测？", "选择电阻档位，断开电源测量。", tag=["tenant_A", "electronics"])
print("✓ 添加: tag=['tenant_A', 'electronics']")

print("\n步骤3：测试单标签查询")
print("-" * 80)
results = cache.search_with_tag("测量", filter_tag="tenant_A")
print(f"查询 '测量' with tag='tenant_A'")
print(f"期望：找到tag包含'tenant_A'的所有记录")
print(f"实际找到 {len(results)} 条:")
for r in results:
    print(f"  ✓ Q: {r['question']} | Tags: {r['tag']} | Sim: {r['similarity']:.4f}")

print("\n步骤4：测试双标签AND查询（必须同时包含）")
print("-" * 80)
results = cache.search_with_tag("测量", filter_tag="tenant_A,vip")
print(f"查询 '测量' with tag='tenant_A,vip' (AND逻辑)")
print(f"期望：只找到tag同时包含'tenant_A'和'vip'的记录")
print(f"实际找到 {len(results)} 条:")
if len(results) == 0:
    print("  ✗ 未找到结果")
else:
    for r in results:
        print(f"  ✓ Q: {r['question']} | Tags: {r['tag']} | Sim: {r['similarity']:.4f}")
        # 验证是否真的同时包含两个标签
        has_both = "tenant_A" in r['tag'] and "vip" in r['tag']
        print(f"    验证: 同时包含tenant_A和vip = {has_both}")

print("\n步骤5：测试另一个双标签AND查询")
print("-" * 80)
results = cache.search_with_tag("", filter_tag="tenant_A,electronics")
print(f"查询 '' with tag='tenant_A,electronics' (AND逻辑)")
print(f"期望：只找到tag同时包含'tenant_A'和'electronics'的记录")
print(f"实际找到 {len(results)} 条:")
if len(results) == 0:
    print("  ✗ 未找到结果")
else:
    for r in results:
        print(f"  ✓ Q: {r['question']} | Tags: {r['tag']} | Sim: {r['similarity']:.4f}")
        has_both = "tenant_A" in r['tag'] and "electronics" in r['tag']
        print(f"    验证: 同时包含tenant_A和electronics = {has_both}")

print("\n步骤6：测试不存在的标签组合")
print("-" * 80)
results = cache.search_with_tag("", filter_tag="tenant_B,tools")
print(f"查询 '' with tag='tenant_B,tools' (AND逻辑)")
print(f"期望：找不到同时包含这两个标签的记录")
print(f"实际找到 {len(results)} 条:")
if len(results) == 0:
    print("  ✓ 正确：没有找到结果")
else:
    for r in results:
        print(f"  ✗ Q: {r['question']} | Tags: {r['tag']}")

print("\n步骤7：测试三标签AND查询")
print("-" * 80)
results = cache.search_with_tag("", filter_tag="tenant_A,tenant_B,vip")
print(f"查询 '' with tag='tenant_A,tenant_B,vip' (AND逻辑)")
print(f"期望：只找到tag同时包含这三个标签的记录")
print(f"实际找到 {len(results)} 条:")
if len(results) == 0:
    print("  ✗ 未找到结果")
else:
    for r in results:
        print(f"  ✓ Q: {r['question']} | Tags: {r['tag']} | Sim: {r['similarity']:.4f}")
        has_all = "tenant_A" in r['tag'] and "tenant_B" in r['tag'] and "vip" in r['tag']
        print(f"    验证: 同时包含三个标签 = {has_all}")



print("\n步骤8：测试三标签AND查询")
print("-" * 80)
results = cache.search_with_tags("测量", filter_tags=["tenant_A","tenant_B","vip"])
print(f"查询 '' with tag='tenant_A,tenant_B,vip' (AND逻辑)")
print(f"期望：只找到tag同时包含这三个标签的记录")
print(f"实际找到 {len(results)} 条:")
if len(results) == 0:
    print("  ✗ 未找到结果")
else:
    for r in results:
        print(f"  ✓ Q: {r['question']} | Tags: {r['tag']} | Sim: {r['similarity']:.4f}")
        has_all = "tenant_A" in r['tag'] and "tenant_B" in r['tag'] and "vip" in r['tag']
        print(f"    验证: 同时包含三个标签 = {has_all}")

print("\n步骤9：测试三RS PRO RS-12 数字万用表")
print("-" * 80)
search_with_tags = cache.search_with_tags(query="RS-12 数字万用表如何测量直流电压？", top_k=1,
                              filter_tags=["RS PRO RS-12 数字万用表"])
results = search_with_tags
print(f"查询 '' with tag='RS PRO RS-12 数字万用表' (AND逻辑)")
if len(results) == 0:
    print("  ✗ 未找到结果")
else:
    for r in results:
        print(f"  ✓ Q: {r['question']} | Tags: {r['tag']} | Sim: {r['similarity']:.4f}")
        has_all = "tenant_A" in r['tag'] and "tenant_B" in r['tag'] and "vip" in r['tag']
        print(f"    验证: 同时包含三个标签 = {has_all}")
print("\n" + "=" * 80)
print("测试完成！")
print("=" * 80)
