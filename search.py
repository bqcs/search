from pymilvus import MilvusClient
import random

# ==================== 初始化 Milvus 客户端 ====================
client = MilvusClient("milvus_demo.db")

# ==================== 创建集合 ====================
# 如果集合已存在，先删除
if client.has_collection(collection_name="demo_collection"):
    client.drop_collection(collection_name="demo_collection")

# 创建新集合，向量维度为 768
client.create_collection(
    collection_name="demo_collection",
    dimension=768,  # The vectors we will use in this demo has 768 dimensions
)

# ==================== 准备数据 ====================
# 待搜索的文本字符串
docs = [
    "Artificial intelligence was founded as an academic discipline in 1956.",
    "Alan Turing was the first person to conduct substantial research in AI.",
    "Born in Maida Vale, London, Turing was raised in southern England.",
]

# 使用随机向量作为模拟的向量表示（768 维）
vectors = [[random.uniform(-1, 1) for _ in range(768)] for _ in docs]

# 构建数据，包含 id、vector、text 和 subject 字段
data = [
    {"id": i, "vector": vectors[i], "text": docs[i], "subject": "history"}
    for i in range(len(vectors))
]

print("Data has", len(data), "entities, each with fields: ", data[0].keys())
print("Vector dim:", len(data[0]["vector"]))

# ==================== 插入数据到集合 ====================
res = client.insert(collection_name="demo_collection", data=data)
print(res)

# ==================== 向量搜索 ====================
# 准备查询向量（如果没有嵌入函数，可以使用随机向量完成演示）
# query_vectors = embedding_fn.encode_queries(["Who is Alan Turing?"])
query_vectors = [[random.uniform(-1, 1) for _ in range(768)]]

# 执行向量搜索，返回最相似的 2 个结果
res = client.search(
    collection_name="demo_collection",  # 目标集合
    data=query_vectors,  # 查询向量
    limit=2,  # 返回的实体数量
    output_fields=["text", "subject"],  # 指定返回的字段
    # filter="subject == 'biology'",  # 在特定字段下进行搜索和筛选
)

print(res)

# ==================== 按条件查询数据 ====================
# 使用过滤表达式查询数据
res = client.query(
    collection_name="demo_collection",
    filter="subject == 'history'",
    output_fields=["text", "subject"],
)
print(res)

# ==================== 按 ID 查询数据 ====================
# 根据指定的 ID 列表查询数据
res = client.query(
    collection_name="demo_collection",
    ids=[0, 2],
    output_fields=["vector", "text", "subject"],
)
print(res)

# ==================== 删除实体 ====================
# 根据 ID 删除实体
res = client.delete(collection_name="demo_collection", ids=[0, 2])
print(res)

# 根据过滤表达式删除实体
res = client.delete(
    collection_name="demo_collection",
    filter="subject == 'biology'",
)
print(res)
