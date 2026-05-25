# 3. 准备分批嵌入(pineline)
# 待嵌入的所有数据chunks=[1,2,3,4,5,6]
# 阈值：3
# 第一批：[1,2,3]
# 第二批：[4,5,6]
validated_chunks = [1,2,3,4,5,6,7]
print(validated_chunks[6:999])
# 待嵌入的所有数据chunks=[1,2]
# 阈值：3
# 第一批：[1,2,3]
total_length = len(validated_chunks)
final_chunks = []
for i in range(0, total_length, 3):
    batch = validated_chunks[i:i + 3]
    # 拼接要嵌入的内容 向量嵌入的内容 把嵌入的向量注入到chunk中
    print(batch)