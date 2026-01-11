import torch
import os
import sys
import configparser
from tqdm import tqdm
from glob import glob
from pymilvus import MilvusClient
# Add visual_bge module to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'FlagEmbedding', 'research', 'visual_bge'))
from visual_bge.modeling import Visualized_BGE
import numpy as np
import cv2
from PIL import Image
img_height = 300
img_width = 300
row_count = 3


class Encoder:
    def __init__(self, model_name: str, model_path: str):
        # self.model = Visualized_BGE(model_name_bge=model_name, model_weight=model_path, from_pretrained='/root/.cache/modelscope/hub/models/BAAI/bge-visualized')
        self.model = Visualized_BGE(model_name_bge=model_name, model_weight=model_path, from_pretrained='/root/autodl-tmp/bge-base-en-v1.5')
        self.model.eval()

    def encode_query(self, image_path: str, text: str) -> list[float]:
        with torch.no_grad():
            query_emb = self.model.encode(image=image_path, text=text)
        return query_emb.tolist()[0]

    def encode_image(self, image_path: str) -> list[float]:
        with torch.no_grad():
            query_emb = self.model.encode(image=image_path)
        return query_emb.tolist()[0]


def generate_embeddings(encoder: Encoder, data_dir: str) -> dict:
    """生成图像数据集的嵌入向量
    
    Args:
        encoder: 编码器实例
        data_dir: 图像数据目录
        
    Returns:
        dict: 图像路径到嵌入向量的字典
    """
    image_list = glob(os.path.join(data_dir, "images", "*.jpg"))  # We will only use images ending with ".jpg"
    image_dict = {}
    for image_path in tqdm(image_list, desc="Generating image embeddings: "):
        try:
            image_dict[image_path] = encoder.encode_image(image_path)
        except Exception as e:
            print(f"Failed to generate embedding for {image_path}. Skipped.")
            continue
    print(f"Number of encoded images: {len(image_dict)}")
    return image_dict


def connect_to_milvus(config_path: str = None) -> MilvusClient:
    """连接到 Milvus 数据库
    
    Args:
        config_path: 配置文件路径，如果为 None 则使用默认路径
        
    Returns:
        MilvusClient: Milvus 客户端实例
    """
    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), '..', 'cloud-vectordb-examples', 'python', 'config.ini')
    
    cfp = configparser.RawConfigParser()
    cfp.read(config_path)
    milvus_uri = cfp.get('example', 'uri')
    token = cfp.get('example', 'token')
    
    milvus_client = MilvusClient(uri=milvus_uri, token=token)
    print(f"Connected to DB: {milvus_uri} successfully")
    return milvus_client


def create_collection(milvus_client: MilvusClient, collection_name: str, dimension: int, enable_dynamic_field: bool = True):
    """创建 Milvus 集合
    
    Args:
        milvus_client: Milvus 客户端实例
        collection_name: 集合名称
        dimension: 向量维度
        enable_dynamic_field: 是否启用动态字段
    """
    milvus_client.create_collection(
        collection_name=collection_name,
        auto_id=True,
        dimension=dimension,
        enable_dynamic_field=enable_dynamic_field,
    )
    print(f"Collection '{collection_name}' created successfully")


def insert_embeddings(milvus_client: MilvusClient, collection_name: str, image_dict: dict):
    """将嵌入向量插入到 Milvus 集合中
    
    Args:
        milvus_client: Milvus 客户端实例
        collection_name: 集合名称
        image_dict: 图像路径到嵌入向量的字典
    """
    data = [{"image_path": k, "vector": v} for k, v in image_dict.items()]
    milvus_client.insert(collection_name=collection_name, data=data)
    print(f"Inserted {len(data)} embeddings into collection '{collection_name}'")


def prepare_collection(milvus_client: MilvusClient, collection_name: str, image_dict: dict, 
                       force_recreate: bool = False, enable_dynamic_field: bool = True):
    """准备集合：检查是否存在，如果不存在则创建并插入数据
    
    Args:
        milvus_client: Milvus 客户端实例
        collection_name: 集合名称
        image_dict: 图像路径到嵌入向量的字典
        force_recreate: 如果为 True，即使集合存在也会删除并重新创建
        enable_dynamic_field: 是否启用动态字段
        
    Returns:
        bool: 如果集合已存在且未重新创建，返回 True；如果创建了新集合，返回 False
    """
    # 检查集合是否存在
    collection_exists = milvus_client.has_collection(collection_name)
    
    if collection_exists:
        if force_recreate:
            print(f"Collection '{collection_name}' exists. Dropping and recreating...")
            milvus_client.drop_collection(collection_name)
            collection_exists = False
        else:
            print(f"Collection '{collection_name}' already exists. Skipping creation and insertion.")
            return True
    
    if not collection_exists:
        if not image_dict:
            print("No image embeddings provided. Cannot create collection.")
            return False
        
        # 创建集合
        dim = len(list(image_dict.values())[0])
        create_collection(milvus_client, collection_name, dim, enable_dynamic_field)
        
        # 插入数据
        insert_embeddings(milvus_client, collection_name, image_dict)
        return False
    
    return True


def search_images(milvus_client: MilvusClient, collection_name: str, query_vec: list[float], 
                  limit: int = 9, metric_type: str = "COSINE") -> list[str]:
    """在 Milvus 集合中搜索相似图像
    
    Args:
        milvus_client: Milvus 客户端实例
        collection_name: 集合名称
        query_vec: 查询向量
        limit: 返回的最大结果数量
        metric_type: 距离度量类型（COSINE, L2, IP等）
        
    Returns:
        list[str]: 检索到的图像路径列表
    """
    search_results = milvus_client.search(
        collection_name=collection_name,
        data=[query_vec],
        output_fields=["image_path"],
        limit=limit,
        search_params={"metric_type": metric_type, "params": {}},
    )[0]
    
    retrieved_images = [hit.get("entity").get("image_path") for hit in search_results]
    return retrieved_images
def create_panoramic_view(query_image_path: str, retrieved_images: list) -> np.ndarray:
    """
    creates a 5x5 panoramic view image from a list of images

    args:
        images: list of images to be combined

    returns:
        np.ndarray: the panoramic view image
    """
    panoramic_width = img_width * row_count
    panoramic_height = img_height * row_count
    panoramic_image = np.full(
        (panoramic_height, panoramic_width, 3), 255, dtype=np.uint8
    )

    # create and resize the query image with a blue border
    query_image_null = np.full((panoramic_height, img_width, 3), 255, dtype=np.uint8)
    query_image = Image.open(query_image_path).convert("RGB")
    query_array = np.array(query_image)[:, :, ::-1]
    resized_image = cv2.resize(query_array, (img_width, img_height))

    border_size = 10
    blue = (255, 0, 0)  # blue color in BGR
    bordered_query_image = cv2.copyMakeBorder(
        resized_image,
        border_size,
        border_size,
        border_size,
        border_size,
        cv2.BORDER_CONSTANT,
        value=blue,
    )

    query_image_null[img_height * 2 : img_height * 3, 0:img_width] = cv2.resize(
        bordered_query_image, (img_width, img_height)
    )

    # add text "query" below the query image
    text = "query"
    font_scale = 1
    font_thickness = 2
    text_org = (10, img_height * 3 + 30)
    cv2.putText(
        query_image_null,
        text,
        text_org,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        blue,
        font_thickness,
        cv2.LINE_AA,
    )

    # combine the rest of the images into the panoramic view
    retrieved_imgs = [
        np.array(Image.open(img).convert("RGB"))[:, :, ::-1] for img in retrieved_images
    ]
    for i, image in enumerate(retrieved_imgs):
        image = cv2.resize(image, (img_width - 4, img_height - 4))
        row = i // row_count
        col = i % row_count
        start_row = row * img_height
        start_col = col * img_width

        border_size = 2
        bordered_image = cv2.copyMakeBorder(
            image,
            border_size,
            border_size,
            border_size,
            border_size,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
        panoramic_image[
            start_row : start_row + img_height, start_col : start_col + img_width
        ] = bordered_image

        # add red index numbers to each image
        text = str(i)
        org = (start_col + 50, start_row + 30)
        (font_width, font_height), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2
        )

        top_left = (org[0] - 48, start_row + 2)
        bottom_right = (org[0] - 48 + font_width + 5, org[1] + baseline + 5)

        cv2.rectangle(
            panoramic_image, top_left, bottom_right, (255, 255, 255), cv2.FILLED
        )
        cv2.putText(
            panoramic_image,
            text,
            (start_col + 10, start_row + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    # combine the query image with the panoramic view
    panoramic_image = np.hstack([query_image_null, panoramic_image])
    return panoramic_image

def main(force_recreate: bool = False, image_only: bool = True, query_text: str = None):
    """主函数
    
    Args:
        force_recreate: 如果为 True，即使集合存在也会删除并重新创建（会重新生成嵌入向量）
        image_only: 如果为 True，只使用图像进行搜索（以图搜图）；如果为 False，使用图像+文本联合搜索
        query_text: 查询文本，仅在 image_only=False 时使用
    """
    # 初始化编码器
    model_name = "BAAI/bge-base-en-v1.5"
    model_path = "/root/autodl-tmp/Visualized_base_en_v1.5.pth"
    data_dir = "/root/autodl-tmp/images_folder"
    encoder = Encoder(model_name, model_path)
    
    # 连接数据库
    milvus_client = connect_to_milvus()
    collection_name = "multimodal_rag_demo"
    
    # 检查集合是否存在
    collection_exists = milvus_client.has_collection(collection_name)
    
    # 如果集合不存在，或者强制重新创建，则需要生成嵌入向量并插入
    if not collection_exists or force_recreate:
        print("Generating embeddings and preparing collection...")
        image_dict = generate_embeddings(encoder, data_dir)
        if not image_dict:
            print("No images found. Exiting.")
            return
        
        prepare_collection(milvus_client, collection_name, image_dict, force_recreate=force_recreate)
    else:
        print(f"Collection '{collection_name}' already exists. Using existing collection.")

    # 搜索示例
    query_image = os.path.join(data_dir, "leopard.jpg")
    
    # 根据搜索模式生成查询向量
    if image_only:
        # 以图搜图：只使用图像生成查询向量
        print("Using image-only search mode (以图搜图)")
        query_vec = encoder.encode_image(image_path=query_image)
    else:
        # 图像+文本联合搜索
        if query_text is None:
            query_text = "phone case with this image theme"
        print(f"Using image+text search mode (图像+文本联合搜索)")
        print(f"Query text: {query_text}")
        query_vec = encoder.encode_query(image_path=query_image, text=query_text)
    
    # 搜索相似图像
    retrieved_images = search_images(milvus_client, collection_name, query_vec, limit=9)
    print(f"Retrieved images: {retrieved_images}")

    # 创建全景视图
    combined_image_path = os.path.join(data_dir, "combined_image.jpg")
    panoramic_image = create_panoramic_view(query_image, retrieved_images)
    cv2.imwrite(combined_image_path, panoramic_image)

    # 显示结果
    combined_image = Image.open(combined_image_path)
    show_combined_image = combined_image.resize((300, 300))
    show_combined_image.show()

if __name__ == "__main__":
    main(image_only=False)
