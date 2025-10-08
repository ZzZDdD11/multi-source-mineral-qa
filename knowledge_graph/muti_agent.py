import json
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import openai
from py2neo import Graph
import re
import logging
from datetime import datetime
import os
import time
import requests


@dataclass
class Memory:
    """记忆数据结构"""
    content: str
    timestamp: int
    type: str  # 'long_term' or 'short_term'
    
    
class MineralQAAgents:
    def __init__(self, 
                 openai_api_key: str,
                 neo4j_uri: str = "bolt://localhost:7687",
                 neo4j_user: str = "neo4j",
                 neo4j_password: str = "password",
                 max_iterations: int = 3,
                 agent_prompts: Dict = None,
                 few_shot_examples: Dict = None):
        """初始化多智能体系统"""
        self.openai_api_key = openai_api_key
        openai.api_key = openai_api_key
        
        # 设置日志记录
        self._setup_logging()
        
        # 连接Neo4j
        self.graph = Graph(neo4j_uri, auth=(neo4j_user, neo4j_password))
        self.logger.info(f"已连接到Neo4j数据库: {neo4j_uri}")
        
        # 记忆系统
        self.long_term_memory: List[Memory] = []
        self.short_term_memory: List[Memory] = []
        self.current_iteration = 0
        self.max_iterations = max_iterations
        
        # 初始化提示词以及few-shot示例
        self._init_prompts(agent_prompts, few_shot_examples)
        
    def _setup_logging(self):
        """设置日志记录系统"""
        # 创建log文件夹
        log_dir = "log"
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        
        # 创建日志记录器
        self.logger = logging.getLogger('MineralQAAgents')
        self.logger.setLevel(logging.INFO)
        
        # 清除已有的处理器
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
        
        # 创建文件处理器
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = os.path.join(log_dir, f"mineral_qa_agents_{timestamp}.log")
        self.file_handler = logging.FileHandler(log_filename, encoding='utf-8')
        self.file_handler.setLevel(logging.INFO)
        
        # 创建格式器
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.file_handler.setFormatter(formatter)
        
        # 只添加文件处理器到记录器
        self.logger.addHandler(self.file_handler)
        
        self.logger.info("日志系统初始化完成")
        
    def _init_prompts(self, agent_prompts: Optional[Dict], few_shot_examples: Optional[Dict]):
        """初始化智能体提示词"""
        self.agent_prompts = agent_prompts or {}
        self.few_shot_examples = few_shot_examples or {}
        self.logger.info("智能体提示词初始化完成")

    # 1) 统一 LLM 调用为 user 角色，减少解释性文本出现
    def _call_llm(self, prompt: str) -> str:
        """调用大语言模型（兼容新旧openai SDK）"""
        try:
            self.logger.info("开始调用大语言模型")
            self.logger.debug(f"输入提示词: {prompt[:200]}...")

            messages = [{"role": "user", "content": prompt}]

            # 优先尝试新SDK
            try:
                from openai import OpenAI  # 新版 SDK
                client = OpenAI(api_key=self.openai_api_key, base_url="https://api.deepseek.com")
                self.logger.info(f"输入提示词为：{messages}")
                response = client.chat.completions.create(
                    model="deepseek-chat",
                    messages=messages,
                    temperature=0.2, max_tokens=800
                )
                result = response.choices[0].message.content.strip() or ""
                self.logger.info("大语言模型调用成功（新SDK）")
                self.logger.debug(f"模型输出: {result[:200]}...")
                return result
            except Exception as e_new:
                self.logger.warning(f"新SDK调用失败，切换到旧SDK：{e_new}")

            # 回退旧SDK（openai==0.x）
            try:
                # 旧SDK使用 api_base，并且需要带 /v1
                if hasattr(openai, "api_base"):
                    openai.api_base = "https://api.deepseek.com/v1"
                elif hasattr(openai, "base_url"):
                    openai.base_url = "https://api.deepseek.com/v1"
                openai.api_key = self.openai_api_key

                response = openai.ChatCompletion.create(
                    model="deepseek-chat",
                    messages=messages,
                    temperature=0.2, max_tokens=800
                )
                # 旧SDK返回是字典
                result = response["choices"][0]["message"]["content"].strip() or ""
                self.logger.info("大语言模型调用成功（旧SDK）")
                self.logger.debug(f"模型输出: {result[:200]}...")
                return result
            except Exception as e_old:
                raise e_old

        except Exception as e:
            self.logger.error(f"大语言模型调用失败: {str(e)}")
            return "抱歉，生成回复时发生错误。"

    def _execute_cypher(self, query: str) -> Tuple[bool, List[Dict]]:
        """执行Cypher查询"""
        try:
            self.logger.info("开始执行Cypher查询")
            self.logger.debug(f"Cypher查询语句: {query}")
            
            result = self.graph.run(query)
            data = [dict(record) for record in result if record is not None]
            
            # 如果结果中包含多个字典
            if data:
                # 获取所有字典中的所有键
                all_keys = set().union(*[d.keys() for d in data])
                
                # 对于每个键,检查是否所有字典都包含该键
                for key in all_keys:
                    if all(key in d for d in data):
                        # 如果是列表类型的值,每个字典都截取前5个
                        if all(isinstance(d[key], list) for d in data):
                            for d in data:
                                d[key] = d[key][:5]
                        # 如果不是列表,整个data只保留前5条记录
                        else:
                            data = data[:5]
                            break
                
                # 对剩余的列表类型的值进行截断
                for item in data:
                    for key, value in item.items():
                        if isinstance(value, list) and len(value) > 5:
                            item[key] = value[:5]
            
            self.logger.info(f"Cypher查询执行成功，返回 {len(data)} 条记录")
            self.logger.debug(f"查询结果: {data}")
            
            return True, data
            
        except Exception as e:
            error_msg = f"Cypher查询执行失败: {str(e)}"
            self.logger.error(error_msg)
            return False, [{"error": str(e)}]

    def _get_all_entities(self) -> List[str]:
        """获取知识图谱中的所有实体节点名称"""
        try:
            self.logger.info("开始获取所有实体节点")
            
            # 查询所有节点的名称
            query = """
            MATCH (n)
            WHERE n.name IS NOT NULL
            RETURN DISTINCT n.name AS entity_name
            ORDER BY entity_name
            """
            
            success, result = self._execute_cypher(query)
            if success:
                entities = [record['entity_name'] for record in result]
                self.logger.info(f"成功获取 {len(entities)} 个实体节点")
                return entities
            else:
                self.logger.error("获取实体节点失败")
                return []
                
        except Exception as e:
            self.logger.error(f"获取实体节点时发生错误: {str(e)}")
            return []

    def _find_correct_entity(self, question: str, entities: List[str]) -> str:
        """使用大模型分析正确的实体名称"""
        try:
            self.logger.info("开始分析正确的实体名称")
            
            # 构建提示词
            entities_text = "\n".join(entities[:])  # 限制实体数量避免提示词过长
            prompt = f"""
            用户问题：{question}
            
            知识图谱中的实体列表：
            {entities_text}
            
            请分析用户问题中提到的矿物实体名称，并从上述实体列表中找出唯一的最可能正确的实体名称。
            如果用户问题中的矿物实体名称有错误或不准确，请指出正确的实体名称。
            
            请按以下格式回答：
            正确实体名称：[实体名称]（注意，仅返回一个正确的实体名称）
            分析原因：[简要说明为什么这个实体是正确的]
            """
            
            result = self._call_llm(prompt)
            self.logger.info("实体名称分析完成")
            self.logger.debug(f"分析结果: {result}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"分析实体名称时发生错误: {str(e)}")
            return f"实体名称分析失败: {str(e)}"

    def decision_agent(self, question: str) -> str:
        """决策智能体"""
        self.logger.info("决策智能体开始工作")
        self.logger.debug(f"输入问题: {question}")
        
        try:
            # 构建记忆上下文
            memory_context = ""
            if self.current_iteration > 0:
                if self.long_term_memory:
                    memory_context += "\n长期记忆：\n" + "\n".join([m.content for m in self.long_term_memory[:]])
                    self.logger.debug(f"添加了 {len(self.long_term_memory[:])} 条长期记忆")
                if self.short_term_memory:
                    memory_context += "\n短期记忆：\n" + "\n".join([m.content for m in self.short_term_memory[-2:]])
                    self.logger.debug(f"添加了 {len(self.short_term_memory[-2:])} 条短期记忆")
            
            prompt = self.agent_prompts.get("decision", "") + memory_context + f"\n问题：{question}"
            examples = self.few_shot_examples.get("decision")
            result = self._call_llm(prompt)
            self.logger.info("决策智能体完成推理")
            self.logger.info(f"决策智能体生成推理路径: {result}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"决策智能体执行失败: {str(e)}")
            raise

    def execution_agent(self, reasoning_path: str) -> Tuple[bool, List[Dict]]:
        """执行智能体"""
        self.logger.info("执行智能体开始工作")
        self.logger.debug(f"推理路径: {reasoning_path}")
        
        try:
            prompt = self.agent_prompts.get("execution", "") + f"\n推理路径：{reasoning_path}"
            examples = self.few_shot_examples.get("execution")
            cypher_query = self._call_llm(prompt)
            
            # 正则提取Cypher查询语句
            cypher_match = re.search(r'```cypher\n(.*?)\n```', cypher_query, re.DOTALL)
            if cypher_match:
                cypher_query = cypher_match.group(1)
                self.logger.debug("成功提取Cypher查询语句")
                self.logger.info(f"执行智能体生成Cypher查询：{cypher_query}")
                print(f"Cypher查询语句：\n{cypher_query}")
            else:
                self.logger.warning("未找到标准格式的Cypher查询，使用原始输出")
            
            success, result = self._execute_cypher(cypher_query)
            
            # 更新短期记忆
            memory_content = f"执行结果：{json.dumps(result, ensure_ascii=False)}"
            self.short_term_memory.append(Memory(
                content=memory_content,
                timestamp=self.current_iteration,
                type="short_term"
            ))
            
            self.logger.info("执行智能体完成工作，已更新短期记忆")
            
            return success, result
            
        except Exception as e:
            self.logger.error(f"执行智能体执行失败: {str(e)}")
            return False, [{"error": str(e)}]

    def evaluation_agent(self, question: str, result: List[Dict]) -> Tuple[bool, str]:
        """评估智能体"""
        self.logger.info("评估智能体开始工作")
        self.logger.debug(f"评估问题: {question}")
        self.logger.debug(f"评估结果: {result}")
        
        try:
            prompt = self.agent_prompts.get("evaluation", "") + f"\n问题：{question}\n查询结果：{json.dumps(result, ensure_ascii=False)}"
            evaluation = self._call_llm(prompt)
            
            # 更新短期记忆
            memory_content = f"评估结果：{evaluation}"
            self.short_term_memory.append(Memory(
                content=memory_content,
                timestamp=self.current_iteration,
                type="short_term"
            ))
            
            # 判断是否成功
            is_success = "正确" in evaluation and "错误" not in evaluation
            
            self.logger.info(f"评估智能体完成工作，评估结果: {'成功' if is_success else '失败'}")
            self.logger.debug(f"评估详情: {evaluation}")
            
            return is_success, evaluation
            
        except Exception as e:
            self.logger.error(f"评估智能体执行失败: {str(e)}")
            return False, f"评估失败: {str(e)}"

    def reflection_agent(self, question: str, reasoning_path: str, evaluation: str) -> str:
        """反思智能体"""
        self.logger.info("反思智能体开始工作")
        self.logger.debug(f"反思推理路径: {reasoning_path}")
        self.logger.debug(f"反思评估结果: {evaluation}")
        
        try:
            # 正常的反思流程
            prompt = self.agent_prompts.get("reflection", "") + f"\n问题：{question}\n推理路径：{reasoning_path}\n评估结果：{evaluation}"
            reflection = self._call_llm(prompt)
            
            # 检查反思结果是否包含"实体名称错误"
            if "实体名称错误" in reflection:
                self.logger.info("检测到实体名称错误，开始实体名称纠正流程")
                
                # 获取所有实体节点
                entities = self._get_all_entities()
                
                if entities:
                    # 使用大模型分析正确的实体名称
                    entity_analysis = self._find_correct_entity(question, entities)
                    
                    # 将实体纠正信息添加到长期记忆
                    entity_correction_memory = f"实体名称纠正：根据用户问题'{question}'，通过检索知识图谱中的所有实体节点，使用大模型分析得出：{entity_analysis}"
                    self.long_term_memory.append(Memory(
                        content=entity_correction_memory,
                        timestamp=self.current_iteration,
                        type="long_term"
                    ))
                    
                    self.logger.info("实体名称纠正信息已添加到长期记忆")
                    
                    # 重新构建包含实体纠正的反思结果
                    updated_prompt = self.agent_prompts.get("reflection", "") + f"\n问题：{question}\n推理路径：{reasoning_path}\n评估结果：{evaluation}\n实体名称纠正：{entity_analysis}"
                    reflection = self._call_llm(updated_prompt)
                else:
                    self.logger.warning("无法获取实体节点，跳过实体名称纠正")
            
            # 更新长期记忆
            self.long_term_memory.append(Memory(
                content=reflection,
                timestamp=self.current_iteration,
                type="long_term"
            ))
            
            self.logger.info("反思智能体完成工作，已更新长期记忆")
            self.logger.debug(f"反思结果: {reflection}")
            
            return reflection
            
        except Exception as e:
            self.logger.error(f"反思智能体执行失败: {str(e)}")
            return f"反思失败: {str(e)}"

    def _run_single_iteration(self, question: str) -> Tuple[bool, List[Dict], str, str]:
        """运行单次迭代"""
        self.logger.info(f"开始第 {self.current_iteration} 轮迭代")
        print(f"\n第 {self.current_iteration} 轮迭代：")
        
        try:
            # 1. 决策
            reasoning_path = self.decision_agent(question)
            print(f"推理路径：{reasoning_path}")

            # 2. 执行
            success, result = self.execution_agent(reasoning_path)
            if not success:
                error_msg = f"执行错误：{result[0]['error']}"
                print(error_msg)
                self.logger.error(error_msg)
                return False, result, reasoning_path, ""
            
            
            # 3. 评估
            is_success, evaluation = self.evaluation_agent(question, result)
            print(f"评估结果：{evaluation}")
            
            if is_success:
                self.logger.info(f"第 {self.current_iteration} 轮迭代成功完成")
                return True, result, reasoning_path, evaluation
            
            # 4. 反思
            reflection = self.reflection_agent(question, reasoning_path, evaluation)
            print(f"反思结果：{reflection}")
            
            self.logger.info(f"第 {self.current_iteration} 轮迭代完成，需要继续迭代")
            return False, result, reasoning_path, evaluation
            
        except Exception as e:
            error_msg = f"第 {self.current_iteration} 轮迭代执行失败: {str(e)}"
            self.logger.error(error_msg)
            print(error_msg)
            return False, [{"error": str(e)}], "", ""

    def _generate_natural_response(self, question: str, result: List[Dict], success: bool) -> str:
        """生成自然语言回复"""
        try:
            if success:
                prompt = f"""
                请根据以下问题和查询结果，生成一个自然、流畅的回答：
                
                问题：{question}
                查询结果：{json.dumps(result, ensure_ascii=False)}
                
                要求：
                1. 使用自然语言描述查询结果
                2. 保持专业性和准确性
                3. 如果结果中包含列表，请用逗号分隔展示
                """
            else:
                prompt = f"""
                知识图谱中未查询到正确结果，请根据问题生成一个合理的回复：
                
                问题：{question}
                
                要求：
                1. 明确说明未能在知识图谱中找到相关信息
                2. 提供一个通用的、合理的回答
                3. 建议用户尝试更换关键词或重新表述问题
                """
            
            response = self._call_llm(prompt)
            print(f"自然语言结果回复：{response}")
            return response
            
        except Exception as e:
            self.logger.error(f"生成自然语言回复失败: {str(e)}")
            return "抱歉，生成回复时发生错误。"

    def process_question(self, question: str) -> Dict:
        """处理用户问题的主流程"""
        self.logger.info(f"开始处理问题: {question}")
        self.current_iteration = 0
        final_result = None
        final_reasoning_path = None
        
        try:
            while self.current_iteration < self.max_iterations:
                self.current_iteration += 1
                
                success, result, reasoning_path, evaluation = self._run_single_iteration(question)
                
                if success:
                    final_result = result
                    final_reasoning_path = reasoning_path
                    self.logger.info(f"问题处理成功，共用了 {self.current_iteration} 轮迭代")
                    break
            
            # 生成自然语言回复
            natural_response = self._generate_natural_response(
                question, 
                final_result if final_result else [], 
                final_result is not None
            )
            
            result_dict = {
                "success": final_result is not None,
                "result": final_result,
                "iterations": self.current_iteration,
                "final_reasoning_path": final_reasoning_path,
                "natural_response": natural_response
            }
            
            self.logger.info(f"问题处理完成: {result_dict}")
            return result_dict
            
        except Exception as e:
            error_msg = f"问题处理过程中发生错误: {str(e)}"
            self.logger.error(error_msg)
            return {
                "success": False,
                "result": None,
                "iterations": self.current_iteration,
                "final_reasoning_path": None,
                "error": str(e),
                "natural_response": "抱歉，处理问题时发生错误。"
            }
        finally:
            # 关闭日志文件处理器
            self._close_logging()
    
    def _close_logging(self):
        """关闭日志文件处理器"""
        if hasattr(self, 'file_handler'):
            self.logger.info("关闭日志文件")
            self.file_handler.close()
            self.logger.removeHandler(self.file_handler)



# 定义Few-shot示例
FEW_SHOT_EXAMPLES = {
    "decision": [
        {
            "example_question": "与方解石属于同一晶类的其他矿物有哪些？",
            "example_reasoning_path": "step1. 查询方解石所属的晶类\tstep2. 查询该晶类下的所有其他矿物"
        },
        {
            "example_question": "与石英属于同一晶系但不同晶类的矿物有哪些？",
            "example_reasoning_path": "step1. 查询石英所属的晶系\tstep2. 查询该晶系下的所有晶类\tstep3. 查询这些晶类下的所有矿物（排除石英所属晶类）"
        },
        {
            "example_question": "哪些矿物与督三水铝石属于同一晶系但不同晶类？",
            "example_reasoning_path": "step1. 查询督三水铝石所属的晶系\tstep2. 查询该晶系下的所有晶类\tstep3. 查询这些晶类下的所有矿物（排除督三水铝石所属晶类）"
        },
        {
            "example_question": "硅钾钙石所属类别中，存在哪些共伴生矿物？",
            "example_reasoning_path": "step1. 查询硅钾钙石的矿物分类信息\tstep2. 查询该分类下与水钒钙石共伴生的矿物\t"
        }
    ],
    "execution": [
        {
            "example_reasoning_path": "step1. 查询方解石所属的晶类\tstep2. 查询该晶类下的所有其他矿物",
            "example_cypher": """
        ```cypher
        MATCH (m1:Mineral {name: '方解石'})-[:晶类]->(cc:晶系晶类)<-[:晶类]-(m2:Mineral)
        WHERE m1.name <> m2.name
        RETURN m2.name as mineral
        ```"""
        },
        {
            "example_reasoning_path": "step1. 查询石英所属的晶系\tstep2. 查询该晶系下的所有晶类\tstep3. 查询这些晶类下的所有矿物（排除石英所属晶类）",
            "example_cypher": """
        ```cypher
        MATCH (m1:Mineral {name: '石英'})-[:晶系]->(cs:晶系晶类)<-[:属于]-(cc:晶系晶类)<-[:晶类]-(m2:Mineral)WHERE NOT (m1)-[:晶类]->(cc)
        RETURN m2.name as mineral
        ```"""
        },
        {
            "example_reasoning_path": "step1. 查询硫羟氯铜石（羟硫氯铜石）所属的晶类\tstep2. 查询该晶类下的所有其他矿物",
            "example_cypher": """
        ```cypher
        MATCH (m1:Mineral {name: '硫羟氯铜石（羟硫氯铜石）'})-[:晶类]->(cc:晶系晶类)<-[:晶类]-(m2:Mineral)
        WHERE m1.name <> m2.name
        RETURN m2.name as mineral
        ```"""
        },
        {
            "example_reasoning_path": "step1. 查询督三水铝石所属的晶系\tstep2. 查询该晶系下的所有晶类\tstep3. 查询这些晶类下的所有矿物（排除督三水铝石所属晶类）",
            "example_cypher": """
        ```cypher
        MATCH (m1:Mineral {name: '督三水铝石'})-[:晶系]->(cs:晶系晶类)<-[:属于]-(cc:晶系晶类)<-[:晶类]-(m2:Mineral)WHERE NOT (m1)-[:晶类]->(cc)
        RETURN m2.name as mineral
        ```"""
        },
        {
            "example_reasoning_path": "step1. 查询硅钾钙石的矿物分类信息\tstep2. 查询该分类下与水钒钙石共伴生的矿物",
            "example_cypher": """
        ```cypher
        MATCH (m1:Mineral {name: '硅钾钙石'})-[:分类]->(category:矿物类别)<-[:分类]-(m2:Mineral)
        WHERE EXISTS((m1)-[:共伴生]->(m2)) OR EXISTS((m2)-[:共伴生]->(m1))
        RETURN DISTINCT m2.name as mineral
        ```"""
        },
    ],
    "evaluation": [
        {
            "example_question": "与方解石属于同一晶类的其他矿物有哪些？",
            "example_result": ["白云石", "菱镁矿", "菱铁矿"],
            "example_evaluation": "正确，返回的都是矿物实体"
        }
    ],
    "reflection": [
        {
            "example_error": "查询返回了晶类而不是矿物",
            "example_reflection": "需要明确指定返回Mineral类型的节点，并在查询中添加标签过滤"
        }
    ]
}

#构建few-shot部分对应提示词
#决策
decision_few_shot = "\t示例:\n"
execution_few_shot = "\t示例:\n"
for index,single_shot in enumerate(FEW_SHOT_EXAMPLES["decision"]):
    decision_few_shot+= f"""
        示例问题{index+1}：{single_shot['example_question']}
        推理路径{index+1}：
            {single_shot['example_reasoning_path']}
"""
decision_few_shot += "\n请分析以下问题并生成推理路径："
# print(decision_few_shot)
#执行
for index,single_shot in enumerate(FEW_SHOT_EXAMPLES["execution"]):
    execution_few_shot += f"""
        示例推理路径{index+1}：
            {single_shot['example_reasoning_path']}
        生成的Cypher查询{index+1}：
{single_shot['example_cypher']}
    """
execution_few_shot += "\n请根据以下推理路径生成Cypher查询，必须使用```cypher和```包围查询语句："
# print(execution_few_shot)


# 定义智能体提示词
AGENT_PROMPTS = {
    "decision": f"""你是一个矿物领域问题分析专家。你的任务是根据长期和短期记忆，分析用户问题，并生成推理路径。
    你需要考虑：
    1. 问题涉及哪些实体（矿物、晶系、晶类等）
    2. 这些实体之间的关系
    3. 需要多少跳才能得到答案

    请注意：
    1. 除了推理路径的判断，不要生成任何无关的推理
    2. 不要对具体事实进行假设或推断，比如不要假设某个矿物属于某个晶系
    3. 推理路径应该只描述需要查询的步骤，而不是具体的查询结果

    {decision_few_shot}""",
    
    "execution": f"""你是一个Neo4j Cypher查询专家。你的任务是根据推理路径生成Cypher查询语句。
    知识图谱包含以下节点类型：
    - 晶系晶类
        例如： 三斜晶系 低级晶族 单斜晶系 四方晶系 等轴晶系 
    - 矿物类别
        例如：碳化物 氮化物 含氧盐 单质及其类似物 氢氧化物
    - Mineral
        例如：单斜羟碳汞石 硫硝铝镍石 水氯硝钾铝石 氟碳钠钙石 奥水碳铀矿
    
    关系类型：
    - 属于：晶系晶类 -> 晶系晶类
        例如：
            单面晶类 --[属于]--> 三斜晶系
            单斜晶系 --[属于]--> 低级晶族
            平行双面晶类 --[属于]--> 三斜晶系
    - 晶系：Mineral -> 晶系晶类
        例如：
            粒铁矾 --[晶系]--> 三斜晶系
            钽铁金红石 --[晶系]--> 四方晶系
            方钍石 --[晶系]--> 等轴晶系
            
    - 分类：Mineral -> 矿物类别
        例如：
            微晶砷铜矿 --[分类]--> 砷化物
            紫硅镁铝石 --[分类]--> 硅酸盐
            二水矾石 --[分类]--> 氢氧化物
            
    - 晶类：Mineral -> 晶系晶类
        例如：
            硅钛钡石 --[晶类]--> 复四方单锥晶类
            氟磷钠钙石 --[晶类]--> 单面晶类
            铅锰钛铁石 --[晶类]--> 菱面体晶类
            
    - 共伴生：Mineral -> Mineral
        例如：
            石膏 --[共伴生]--> 水硫硝镍铝石
            针铁矿 --[共伴生]--> 硫硝铝镍石
            赤铜矿 --[共伴生]--> 孔雀石
    
    注意：
        1.生成的代码需要保证能在知识图谱中单次执行得到结果。
    {execution_few_shot}""",

    
    "evaluation": """你是一个知识图谱查询结果评估专家。你的任务是评估查询结果是否符合问题要求。
    你需要检查：
    1. 查询是否成功执行
    2. 返回的实体类型是否正确
    3. 返回的结果是否完整
    
    示例：
    问题1：与方解石属于同一晶类的其他矿物有哪些？
    查询结果1：["白云石", "菱镁矿", "菱铁矿"]
    评估1：正确，返回的都是矿物实体

    问题2：镍橄榄石的同晶类矿物有哪些？
    查询结果2：["斜方双锥晶类"]
    评估2：错误，问题要求查询同晶类矿物，但查询结果只返回了晶类

    问题3：与美钠闪石属于同一晶类的其他矿物有哪些？
    查询结果3：[]
    评估3：错误，问题要求查询同晶类矿物，但查询结果为空
    
    请评估以下查询结果：""",
    
    "reflection": """你是一个问题解决反思专家。你的任务是分析问题解决过程中的错误和成功经验。
    你需要：
    1. 分析错误原因：请给出错误类型，并分析原因
    2. 提供改进建议

    错误类型以及原因，包含以下：
    1.实体名称错误：用户问题中实体名称错误，可能会导致查询结果为空（优先考虑）
    2.查询结果类型错误：查询结果类型与用户问题要求不符
    3.其他原因
    
    示例：
    问题1：与美钠闪石属于同一晶类的其他矿物有哪些？
    系统返回结果1：[]
    评估结果1：错误，问题要求查询同晶类矿物，但查询结果为空
    反思1：
        1）错误原因：实体名称错误，用户问题中涉及的是美钠闪石，但查询结果为空，考虑是否是用户问题中实体名称错误。
        2）改进建议：替换为与美钠闪石名称近似的矿物，并进行查询。

    问题2：与方解石属于同一晶类的其他矿物有哪些？
    系统返回结果2：["三方晶系"]
    评估结果2：错误，问题要求查询同晶类矿物，但查询结果只返回了晶系
    反思2：
        1）错误原因：查询结果类型错误，查询结果类型与用户问题要求不符
        2）改进建议：在查询中添加标签过滤，只返回Mineral类型的节点
    
    请分析以下情况："""
}




#批量测试 
if __name__ == "__main__":
    #读取mineral_qa_dataset.json
    import json
    import os

    with open("mineral_qa_dataset.json", "r", encoding="utf-8") as f:
        test_data = json.load(f)

    # 筛选qa_type为"矿物-晶类-矿物"的问题
    mineral_crystal_questions = [q for q in test_data if q.get("qa_type") == "矿物-晶类-矿物"]

    print(f"总问题数量: {len(test_data)}")
    print(f"矿物-晶类-矿物类型问题数量: {len(mineral_crystal_questions)}")

    # 筛选qa_type为"矿物-晶系-晶类-矿物"的问题
    m_s_t_m_questions = [q for q in test_data if q.get("qa_type") == "矿物-晶系-晶类-矿物"]
    print(f"矿物-晶系-晶类-矿物类型问题数量: {len(m_s_t_m_questions)}")

    #读取mineral_qa_dataset_v2.json
    with open("mineral_qa_dataset_v2.json", "r", encoding="utf-8") as f:
        test_data_v2 = json.load(f)
    # 筛选qa_type为"矿物-矿物类别-共伴生矿物"的问题
    m_mt_cm_questions = [q for q in test_data_v2 if q.get("qa_type") == "矿物-矿物类别-共伴生矿物"]

    print(f"矿物-矿物类别-共伴生矿物问题数量: {len(m_mt_cm_questions)}")


# # 使用示例
# api_key = "sk-94c661ad316c4d45adff3e2e38fa44d8"  # 替换为您的OpenAI API密钥

# #将批量测试的问题和结果保存在result文件夹中

# if not os.path.exists("result"):
#     os.makedirs("result")

#测试矿物-晶类-矿物类型问题
# 处理筛选后的问题
# for i, question in enumerate(mineral_crystal_questions[:10]):
#     result = qa_system.process_question(question['question'])
#     print(f"处理第 {i+1} 个矿物-晶类-矿物问题: {question['question']}")
#     print(result)
    
#     # 将结果保存到result文件夹中
#     result_filename = f"result/mineral_crystal_question_{i+1}.json"
#     with open(result_filename, "w", encoding="utf-8") as f:
#         json.dump({
#             "question": question,
#             "result": result
#         }, f, ensure_ascii=False, indent=2)
    
#     print(f"结果已保存到: {result_filename}\n")

# print(f"完成处理 {len(mineral_crystal_questions)} 个矿物-晶类-矿物类型问题")

#测试矿物-晶系-晶类-矿物类型问题
# 处理筛选后的问题
# for i, question in enumerate(m_s_t_m_questions[:50]):
#     qa_system = MineralQAAgents(
#         api_key,
#         agent_prompts=AGENT_PROMPTS,
#         few_shot_examples=FEW_SHOT_EXAMPLES
#     )
#     result = qa_system.process_question(question['question'])
#     print(f"处理第 {i+1} 个矿物-晶系-晶类-矿物问题: {question['question']}")
#     print(result)
    
#     # 将结果保存到result文件夹中
#     result_filename = f"result/m_s_t_m_question_{i+1}.json"
#     with open(result_filename, "w", encoding="utf-8") as f:
#         json.dump({
#             "question": question,
#             "result": result
#         }, f, ensure_ascii=False, indent=2)
# print(f"完成处理 {len(m_s_t_m_questions[:50])} 个矿物-晶系-晶类-矿物类型问题")

