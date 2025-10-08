import pandas as pd
import json
from tqdm import tqdm
import xgboost as xgb
import jieba
import re
from jieba import analyse
from gensim import corpora
from gensim import models
from gensim import similarities
from simtext import similarity

from pprint import pprint
import jieba
import re
from elasticsearch import Elasticsearch

import requests
from openai import OpenAI 
import copy

class FeatureHandler:
    def __init__(self, terminology_file='/home/liuchengjian/QA_system/XgBoost/mineral_list.txt', stop_words_file='/home/liuchengjian/QA_system/XgBoost/stopwords/cn_stopwords.txt'):
        self.terminology = open(terminology_file).readlines()
        self.answer_source_id = {'unkonw': 0, 'baidu': 1, 'wiki': 2, 'google': 3, 'bing': 4, 'sougou': 5, 'nimrf': 6}
        jieba.load_userdict(terminology_file)  # 加载词典，补充默认词典
        analyse.set_stop_words(stop_words_file) # 加载停用词
        self.sim = similarity()
        
    def get_terminology_nums(self, text):
        nums = 0
        for t in self.terminology:
            if t.strip() in text:
                nums += 1
        return nums
        
    def get_answer_source(self, source_name):
        return self.answer_source_id[source_name]
    
    def get_text_len(self, text):
        return len(text)
    
    def get_words_nums(self, text):
        text = text.strip()  #去前后的空格
        text = re.sub(r"[0-9\s+\.\!\/_,$%^*()?;；:-【】+\"\']+|[+——！，;:。？、~@#￥%……&*（）]+", "", text) #去标点符号
        # analyse.set_stop_words('./stopwords/cn_stopwords.txt') # 加载停用词
        rel = jieba.lcut(text, cut_all=False)
        rel = analyse.extract_tags(''.join(rel)) #去掉停用词
        return len(rel)
    
    def get_tf_idf_similarity(self, text, doc):
        docs = [doc, '']
        # 1 分词
        # 1.1 历史比较文档的分词
        all_location_list = []
        for doc in docs:
            doc_list = [word for word in jieba.cut_for_search(doc)] 
            all_location_list.append(doc_list)

        # 1.2 测试文档的分词
        doc_test = text
        doc_test_list = [word for word in jieba.cut_for_search(doc_test)] 
        # 2 制作语料库
        # 2.1 获取词袋
        dictionary = corpora.Dictionary(all_location_list)

        # 2.2 制作语料库
        # 历史文档的二元组向量转换
        corpus = [dictionary.doc2bow(doc) for doc in all_location_list]
        # 测试文档的二元组向量转换
        doc_test_vec = dictionary.doc2bow(doc_test_list)

        # 3 相似度分析
        # 3.1 使用TF-IDF模型对语料库建模
        tfidf = models.TfidfModel(corpus)
        # 获取测试文档中，每个词的TF-IDF值
        tfidf[doc_test_vec]

        # 3.2 对每个目标文档，分析测试文档的相似度
        index = similarities.SparseMatrixSimilarity(tfidf[corpus], num_features=len(dictionary.keys()))
        sim = index[tfidf[doc_test_vec]]
        # 根3.3 据相似度排序
        # sorted(enumerate(sim), key=lambda item: -item[1])
        return sim[0]
    
    def get_simtext_score(self, text, docs):
        # simtext可以计算两文档间四大文本相似性指标，分别为：
        #     Sim_Cosine cosine相似性
        #     Sim_Jaccard Jaccard相似性
        #     Sim_MinEdit 最小编辑距离
        #     Sim_Simple 微软Word中的track changes
        res = self.sim.compute(text, docs)
        return [v for k, v in res.items()]
    
    def get_features(self, json_text, query):
        terminology_nums = self.get_terminology_nums(json_text['entire_answer'])
        # 后续修改，添加answer_source字段
        answer_source = self.get_answer_source('unkonw' if 'answer_source' not in json_text else json_text['answer_source'])
        text_len = self.get_text_len(json_text['entire_answer'])
        words_nums = self.get_words_nums(json_text['entire_answer'])
        tf_idf_similarity = self.get_tf_idf_similarity(query, json_text['entire_answer'])
        simtext_score  = self.get_simtext_score(query, json_text['entire_answer'])
        
        return [terminology_nums, answer_source, text_len, words_nums, tf_idf_similarity, *simtext_score]
feature_handler = FeatureHandler()

# ES检索召回 
es=Elasticsearch(hosts='http://localhost:9200')
jieba.load_userdict('/home/liuchengjian/QA_system/XgBoost/mineral_list.txt')  # 加载词典，补充默认词典
analyse.set_stop_words('/home/liuchengjian/QA_system/XgBoost/stopwords/cn_stopwords.txt') # 加载停用词

def get_words(text):
    text = text.strip()  #去前后的空格
    text = re.sub(r"[0-9\s+\.\!\/_,$%^*()?;；:-【】+\"\']+|[+——！，;:。？、~@#￥%……&*（）]+", "", text) #去标点符号
    # analyse.set_stop_words('./stopwords/cn_stopwords.txt') # 加载停用词
    rel = jieba.lcut(text, cut_all=False)
    # print(rel)
    rel = analyse.extract_tags(''.join(rel))
    # print(rel)  
    query_mineral_word = []
    for q in rel:
        if q in mineral_words:
            query_mineral_word.append(q) 
    return ''.join(query_mineral_word)

query_body = '''{
  "query": {
    "match": {'#':query} 
  },
  "size": 20
}
'''

# 加载xgb模型
w = 0.1
threshold = 10
top_k = 3
model_xgb = xgb.Booster()
model_xgb.load_model("/home/liuchengjian/QA_system/XgBoost/model/xgb_v1.model")

#读取矿物词表
with open('/home/liuchengjian/QA_system/Data/mineral_list.txt') as minreal_words_file:
    mineral_words = [x.strip() for x in minreal_words_file.readlines()]
    mineral_words = sorted(mineral_words, key=lambda x : len(x), reverse=True)

                 
def document_retrieval(query):
    query = get_words(query)
    
    if query == '':
        return None
    # q = analyse.extract_tags(q) 

    # 请求头
    _QUERY_TYPE = {'wiki':'中文名', 'baidu':'title', 'nimrf':'name'}


    # print('wiki检索个数：')
    result_wiki = es.search(index="wiki", body=eval(query_body.replace('#', _QUERY_TYPE['wiki'])))
    # pprint(len(result_wiki['hits']['hits']))
    result_wiki = result_wiki['hits']['hits']

    # print('baidu检索个数：')
    result_baidu = es.search(index="baidu", body=eval(query_body.replace('#', _QUERY_TYPE['baidu'])))
    # pprint(len(result_baidu['hits']['hits']))
    result_baidu = result_baidu['hits']['hits']

    # print('nimrf检索个数：')
    result_nimrf = es.search(index="nimrf", body=eval(query_body.replace('#', _QUERY_TYPE['nimrf'])))
    # pprint(len(result_nimrf['hits']['hits']))
    result_nimrf = result_nimrf['hits']['hits']

    result = result_nimrf[:top_k-1] + result_wiki[:top_k-1]

    # 获取特征值
    feature_scores = [] 
    for doc in result:
        feature_score = []
        text = {'entire_answer': str(doc['_source'])}
        feature_score = feature_handler.get_features(text, query)
        feature_score.append(doc['_score']) # ES score 
        feature_scores.append(feature_score)

    # 制作推理数据
    infer_data = pd.DataFrame(feature_scores, columns=['terminology_nums', 'answer_source', 'text_len', 'words_nums',
           'tf_idf_similarity', 'Sim_Cosine', 'Sim_Jaccard', 'Sim_MinEdit',
           'Sim_Simple', 'ES_score'])
    infer_data_dm = xgb.DMatrix(infer_data)

    # 重排序
    preds = model_xgb.predict(infer_data_dm)
    combined = zip(result, preds*w+infer_data['ES_score']*(1-w)) 
    sorted_combined = sorted(combined, key=lambda x: x[1], reverse=True)  
    sorted_docs, sorted_scores = zip(*sorted_combined)  
    return sorted_docs[:top_k]


# 检索和生成结合，OpenAI接口 
import requests
from openai import OpenAI 

def openai_api(query_messages, model_config):
    base_url = "http://127.0.0.1:8000/v1/"
    client = OpenAI(api_key="EMPTY", base_url=base_url) 
    messages = [
        {
            "role": "system",
            "content": "你是矿言助手（MineralGenius），是基于通用大模型微调而成，专门用于矿物领域的大模型。",
        },
        {
            "role": "user",
            "content": "从现在开始，你的名字叫矿言助手（MineralGenius），是基于通用大模型微调而成，拥有广泛的矿物学知识和语言理解能力，可以回答各种矿物问题并提供有用的信息。"
        },
        {
            "role": "assistant",
            "content": "好的,从现在开始,我的名字叫做矿言助手（MineralGenius）,我会尽力回答各种矿物问题并提供有用的信息。请问有什么我可以帮助您的吗?"
        }
    ] 
    messages.extend(query_messages)
    # print(messages)
    response = client.chat.completions.create(
        model="chatglm3-6b",
        messages=messages,
        stream=model_config['use_stream'],
        max_tokens=model_config['max_tokens'],
        temperature=model_config['temperature'], 
        top_p=model_config['top_p'])
    
    return response

def get_answer_api(query_messages, model_config=None):
    query_messages_api = copy.deepcopy(query_messages)
    model_config = model_config
    model_config['use_stream'] = True # 默认网页全部使用流式回复
    query = query_messages_api[-1]['content']
    history = ''
    for i in range(0, len(query_messages_api)-1, 2):
        history += f"问题: {query_messages_api[i]['content']}\n"
        history += f"答案: {query_messages_api[i+1]['content']}\n"
    docs = document_retrieval(query)
    cn_name = {'wiki':'中文名', 'nimrf':'name'}
    prompt_with_docs = '' 
    
    if docs is not None and len(docs) == top_k:
        name = [docs[i]['_source'][cn_name[docs[i]['_index']]] for i in range(top_k)]
#         prompt_with_docs = f'''
#         ## 以下是关于矿物{name[0]},{name[1]},{name[2]}的知识文档
        # {name[0]}:
        # {docs[0]['_source']}
        # {name[1]}:
        # {docs[1]['_source']}
        # {name[2]}:
        # {docs[2]['_source']}

#         ## 问题 
#         {query}

#         ## 任务
#         请根据问题中提到的矿物知识文档找出对应答案，不要捏造和生成和矿物无关的回答，以最简洁和精炼的文本回复。  
#         '''
        prompt_with_docs = f'''  
        <指令>根据已知矿物知识文档，专业、完整地来回答问题。如果无法从中得到答案，请说 “根据已知信息无法回答该问题”，不允许在答案中添加编造成分，答案请使用中文。 </指令>\n
        <矿物知识文档> 
        {name[0]}:
        {docs[0]['_source']}
        {name[1]}:
        {docs[1]['_source']}
        {name[2]}:
        {docs[2]['_source']}
        </矿物知识文档>
        <历史对话> 
        {history}
        </历史对话>
        <问题>
        {query}
        </问题>
        '''
    
    prompt_with_gpt = f'''
    <指令>
    你是chatMineral，矿物学智能问答助手，尽量充分详实地回答用户的矿物学问题，不要捏造和生成和矿物无关的回答。
    </指令> 
    
    <问题>
    {history} 
    问题: {query}
    答案: 
    '''
    
    url = 'http://localhost:8000'
    ans = []

    if docs is not None and len(docs) == top_k:
        prompt = prompt_with_docs
    else:
        prompt = prompt_with_gpt
    query_messages_api[-1]['content'] = prompt  
    print(query_messages_api)
    try:
        # # print(prompt)
        # req_data = {"prompt": prompt, "history": []} 
        # rsp =requests.post(url,data=json.dumps(req_data))
        rsp = openai_api(query_messages_api, model_config)
        # if '无法回答' in rsp:
        #     req_data = {"prompt": prompt_with_gpt, "history": []} 
        #     rsp =requests.post(url,data=json.dumps(req_data))
        #     rsp = rsp.json()['response']
        return rsp, docs
    except Exception as E:
        print(str(E))
        return str(E), docs

    
# 检索和生成结合，普通接口
def get_answer(query, top_k=3):
    docs = document_retrieval(query)
    cn_name = {'wiki':'中文名', 'nimrf':'name'}
    prompt_with_docs = '' 
    
    if docs is not None and len(docs) == top_k:
        name = [docs[i]['_source'][cn_name[docs[i]['_index']]] for i in range(top_k)]
        prompt_with_docs = f'''
        ## 以下是关于矿物{name[0]},{name[1]},{name[2]}的知识文档
        {name[0]}:
        {docs[0]['_source']}
        {name[1]}:
        {docs[1]['_source']}
        {name[2]}:
        {docs[2]['_source']}

        ## 问题 
        {query}

        ## 任务
        请根据问题中提到的矿物知识文档找出对应答案，不要捏造和生成和矿物无关的回答，以最简洁和精炼的文本回复。 
        如果文档中不包含问题相关的答案，请仅回复: #无法回答#
        如果文档中包含答案，请直接回复答案
        '''
    
    prompt_with_generator = f'''
    ## 任务
    你是一个矿物学专家，请回答用户的矿物学问题，不要捏造和生成和矿物无关的回答，以最简洁和精炼的文本回复。

    ## 问题
    {query}
    '''
    
    url = 'http://localhost:8000'
    ans = []

    if docs is not None and len(docs) == top_k:
        prompt = prompt_with_docs
    else:
        prompt = prompt_with_generator
    try:
        # print(prompt)
        req_data = {"prompt": prompt, "history": []} 
        rsp =requests.post(url,data=json.dumps(req_data))
        rsp = rsp.json()['response']
        if '无法回答' in rsp:
            req_data = {"prompt": prompt_with_generator, "history": []} 
            rsp =requests.post(url,data=json.dumps(req_data))
            rsp = rsp.json()['response']
        return rsp, docs
    except Exception as E:
        print(str(E))
        return str(E), docs
    

if __name__ == '__main__':
    rsp = get_answer_api([{'role': 'user', 'content': '石墨一般用于什么'}])