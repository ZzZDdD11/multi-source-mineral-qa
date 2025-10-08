import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # 基础配置
    DEBUG = os.getenv('DEBUG', 'False').lower() == 'true'
    HOST = os.getenv('HOST', '0.0.0.0')
    PORT = int(os.getenv('PORT', 5000))
    
    # OpenAI配置
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
    LLM_MODEL = os.getenv('LLM_MODEL', 'gpt-3.5-turbo')
    
    # Neo4j配置
    NEO4J_URI = os.getenv('NEO4J_URI', 'bolt://localhost:7687')
    NEO4J_USER = os.getenv('NEO4J_USER', 'neo4j')
    NEO4J_PASSWORD = os.getenv('NEO4J_PASSWORD', '12345678')
    
    # Elasticsearch配置
    ES_HOST = os.getenv('ES_HOST', 'localhost')
    ES_PORT = int(os.getenv('ES_PORT', 9200))
    
    # API端点
    INTENT_CLASSIFIER_URL = os.getenv('INTENT_CLASSIFIER_URL', 'http://localhost:5001')
    KNOWLEDGE_GRAPH_URL = os.getenv('KNOWLEDGE_GRAPH_URL', 'http://localhost:5002')
    RAG_URL = os.getenv('RAG_URL', 'http://localhost:5003')
    UNIFIED_QA_URL = os.getenv('UNIFIED_QA_URL', 'http://localhost:5004')