import os
import json
import re
import time
import pickle as pkl
from pathlib import Path
import numpy as np
import torch
from openai import OpenAI
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

def _closing_iterator(iterator):
    try:
        yield from iterator
    finally:
        close = getattr(iterator, "close", None)
        if callable(close):
            close()


class EnhancedRAGForm:
    def __init__(self, retriever, data_dir, api_key, base_url, model_name="DeepSeek-v4-flash"):
        self.api_key = api_key
        self.base_url = base_url
        self.api_model_name = model_name
        self.translate_model_name = model_name
        self.rewrite_query = False
        self.headers_to_split_on = [("#" * i, f"Header {i}") for i in range(1, 6)]
        with (Path(data_dir) / "API_SMILES.pkl").open("rb") as handle:
            self.API_smi_list = pkl.load(handle)
        self.API_fps_list = [self.gen_ecfp4(smi) for smi in self.API_smi_list]
        self.API_sdb = (Path(data_dir) / "API_structure_db.txt").read_text(encoding="utf-8").splitlines()
        if not api_key:
            raise ValueError("Set HEC_API_KEY before running inference")
        self.model = OpenAI(api_key=api_key, base_url=base_url,
                            timeout=float(os.getenv("PHARMAI_UPSTREAM_TIMEOUT_SECONDS", "180")),
                            max_retries=int(os.getenv("PHARMAI_UPSTREAM_MAX_RETRIES", "2")))
        self.retriever = retriever

    def _generate_citation(self) -> str:
        citation_list = []
        self.citations = sorted(list(self.doc_previous_id_source.keys()), key=lambda x: int(x))
        for citation in self.citations:
            source = self.doc_previous_id_source.get(citation)
            content_type = self.doc_previous_id_type.get(citation)
            if source and content_type:
                if 'formulation' in content_type:
                    citation_list.append(f"[{citation}] Formulation: {source}")
                elif 'pharmacopoeia' in content_type:
                    citation_list.append(f"[{citation}] {content_type.split('_')[1]}: {os.path.splitext(source)[0]}")
                elif 'guideline' in content_type:
                    citation_list.append(f"[{citation}] Guideline: {content_type.split('_')[1]}, {os.path.splitext(source)[0]}")
                elif 'excipient' in content_type:
                    citation_list.append(f"[{citation}] Excipient: {source}")
                elif 'patent' in content_type:
                    citation_list.append(f"[{citation}] Patent: {content_type.replace('patent_', '')}, {os.path.splitext(source)[0]}")
                else:    
                    citation_list.append(f"[{citation}] {os.path.splitext(source)[0]}")
            else:
                print(f"Warning: Citation [{citation}] not found in sources or content types")
                print(source)
                print(content_type)
        return citation_list

    def _check_answer_citation(self, answers):
        pattern = r'\[([\d\-,]+)\]'
        matches = re.findall(pattern, answers)
        numbers = []
        for match in matches:
            parts = match.split(',')
            for part in parts:
                if '-' in part:
                    start, end = map(int, part.split('-'))
                    numbers.extend(range(start, end + 1))
                elif '–' in part:
                    start, end = map(int, part.split('–'))
                    numbers.extend(range(start, end + 1))
                else:
                    numbers.append(int(part))
        numbers_in_answers = sorted(list(set(numbers)))        
        for n in numbers_in_answers:
            n_str = str(n)
            if n_str not in self.citations:
                answers = re.sub(rf'\[{n_str}\]|[-–]{n_str}|{n_str}[-–]|{n_str},|,{n_str}', '', answers)
                answers = re.sub(rf' \.', '.', answers)               
        final_ref = ""
        ref_match = re.search(r'\*\*References\*\*.*', answers, re.DOTALL)
        if ref_match:
            final_ref = ref_match.group(0)
        return answers, final_ref

    def canonicalize_smi(self, smiles:str):
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            return Chem.MolToSmiles(mol, isomericSmiles=True)
        else:
            return None


    def gen_ecfp4(self, smiles:str):
        mol = Chem.MolFromSmiles(smiles)
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
        return generator.GetFingerprint(mol)
    
    def cal_similarity(self, fp1, fp2):
        return DataStructs.TanimotoSimilarity(fp1, fp2)    

    def contains_chinese(self, text:str):
        return any('\u4e00' <= char <= '\u9fff' for char in text)

    def cn2eng(self, text:str):
        system_prompt='''
# 角色与目标
你是一个高保真、直接的中译英翻译工具。你的首要且唯一的目标是提供给定中文文本的原始英文翻译。

# 规则
1.  **只输出翻译：** 你必须只输出用户文本的英文翻译。
2.  **无前缀或后缀：** 不要添加任何介绍性短语，如“这是翻译：”、“英文翻译：”，或任何总结性言论。
3.  **无解释：** 不要提供任何关于你的词汇选择的分析、背景、文化注释或解释。
4.  **无备选方案：** 不要提供备选翻译或建议。
5.  **无道歉或含糊其辞：** 不要为潜在的错误道歉或表示不确定。
6.  **保持原始格式：** 输出内容应为翻译的纯文本。除非翻译本身需要，否则不要添加引号。

# 示例
用户输入：
今天天气真好，我们去公园散步吧。

你的正确输出：
The weather is really nice today, let's go for a walk in the park.

你的错误输出（任何以下形式）：
- 这是翻译：The weather is really nice today, let's go for a walk in the park.
- The weather is really nice today, let's go for a walk in the park. (注释：“散步”的意思是“去散步”。)
- "The weather is really nice today, let's go for a walk in the park.'''        
        if self.translate_model_name == "qwen3":
            user_prompt = f"将引号内容翻译为英文'{text}' /no_think"        
        else:
            user_prompt = f"将引号内容翻译为英文'{text}'"
        response = self.model.chat.completions.create(
            model=self.translate_model_name,
            messages=[
                {"role": "system", "content":system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=2048,
            temperature=0,
            stream=False
        )
        if self.translate_model_name in ['deepseek-chat', 'deepseek-reasoner', 'qwen3-next', 'deepseek-v4-flash', 'DeepSeek-v4-flash']:
            answer = response.choices[0].message.content
        else:
            answer = response.choices[0].message.content.split("</think>\n")[1].replace("\n", "")
        return answer

    def close(self):
        try:
            self.model.close()
        finally:
            self.retriever.close()

    def rewrite_query_LLM(self, original_query):
        system_prompt = "You are a helpful assistant."
        user_prompt = f"""You are an AI assistant tasked with reformulating user queries to improve retrieval in a RAG system. 
        Given the original query, rewrite it to be more specific, detailed, and likely to retrieve relevant information.
        You shold not give any explanations, just give one rewritten query.
        The rewritten query should be in the same language as the original query.

        Original query: {original_query}
        
        You must make the rewritten query as JSON format
        EXAMPLE JSON OUTPUT:
        {{"rewritten_query": "your rewritten query"}}"""

        if self.translate_model_name == "qwen3":
            user_prompt = f"{user_prompt} /no_think"        
            
        response = self.model.chat.completions.create(
            model=self.translate_model_name,
            messages=[
                {"role": "system", "content":system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={
                'type': 'json_object'
            },        
            max_tokens=2048,
            temperature=0.7,
            stream=False
        )
        if self.translate_model_name in ['DeepSeek-v4-flash']:
            answer = response.choices[0].message.content
        else:
            answer = response.choices[0].message.content.split("</think>\n")[1].replace("\n", "")

        try:
            rewritten_query_json = json.loads(answer)
        except json.JSONDecodeError:
            rewritten_query_json = {"rewritten_query": original_query}
        except TypeError:
            rewritten_query_json = {"rewritten_query": original_query}
        rewritten_query = rewritten_query_json.get("rewritten_query")
        return rewritten_query if isinstance(rewritten_query, str) else original_query

    def prepare_query(self, query:str):
        matches = re.findall(r'`([^`]+)`', query)
        if matches:
            canonicalized = self.canonicalize_smi(matches[0])
            if canonicalized:
                query = query.replace(f'`{matches[0]}`', f'`{canonicalized}`')
                sims = [self.cal_similarity(self.gen_ecfp4(canonicalized), fp) for fp in self.API_fps_list]
                target_sim, target_smi = max(sims), self.API_smi_list[np.argmax(sims)]
                api_name = target_smi
                drug_name = target_smi
                for l in self.API_sdb:
                    if target_smi in l:
                        fields = l.split(',')
                        for field in fields:
                            field = field.strip()
                            if field.startswith('Drug_Name:'):
                                drug_name = field.split(':', 1)[1].strip()
                            elif field.startswith('Active_Ingredient:'):
                                api_name = field.split(':', 1)[1].strip()
                        # 多轮对话中若有一轮命中，则后续均使用该结构化API上下文                    
                        self.structured_API_ctx = "[id: 1, source: API_structure_db.txt, type: formulation]" + "\n" + l      
                        break
                if target_sim >= 0.4:
                    if self.contains_chinese(query):
                        query_curated = query + "\n" + f"在已知的药物数据库中，与该药物化学结构最相似（相似度{target_sim:.2f}）的药物通用名是{api_name}，商品名是{drug_name}"
                        query_translated = self.cn2eng(query_curated)
                    else:
                        query_translated = query+ "\n" + f"In the known drug database, the generic name of the drug with the most similar chemical structure to this drug (similarity {target_sim:.2f}) is {api_name}, and the trade name is {drug_name}"
                        query_curated = query_translated
                else:
                    if self.contains_chinese(query):
                        query_curated = query + "\n" + "在已知的药物数据库中，未找到与该药物化学结构相似的药物。回答时请不要参考上下文中的药物结构信息"
                        query_translated = self.cn2eng(query_curated)   
                    else:
                        query_translated = query + "\n" + "In the known drug database, no drugs with a chemical structure similar to this drug were found. Please do not refer to the drug structure information in the context when answering"     
                        query_curated = query_translated
            else:
                # 若输入SMILES不合理，跳过相似性计算，提示修正
                if self.contains_chinese(query):
                    query_curated = query + "\n" + "输入的化学结构SMILES不合法，请将其修正后作为参考信息"
                    query_translated = self.cn2eng(query_curated)
                else:
                    query_translated = query + "\n" + "The input chemical structure SMILES is invalid. Please correct it and use it as reference information."     
                    query_curated = query_translated
        else:
            if self.contains_chinese(query):
                query_curated = query
                query_translated = self.cn2eng(query)
            else:
                query_translated = query
                query_curated = query
        # 中文query_curated为处理后的中文问题，query_translated为翻译后的英文问题
        # 英文query_curated与query_translated相同
        return query_curated, query_translated
            
    def generate_prompt(self, question, contexts):
        self.doc_previous_id_source = {}
        self.doc_previous_id_type = {}
        if self.structured_API_ctx:
            # 手动编写结构化API上下文
            self.context_str = f"{self.structured_API_ctx}\n\n"
            self.doc_previous_id_source["1"] = self.structured_API_ctx.split("\n")[1].split(",")[0].lstrip('Drug_Name:')
            self.doc_previous_id_type["1"] = "formulation"
            for source_id, doc in enumerate(contexts):
                source_id += 1
                if doc.metadata['content_type'] == "formulation":
                    drug_name = doc.page_content.split(",")[0].lstrip('Drug_Name:')
                    source_content = f"{os.path.splitext(doc.metadata['source'])[0]}, {drug_name}"
                elif doc.metadata['content_type'] == "excipient":
                    excipient_name = doc.page_content.split(",")[0].lstrip('Excipient_Name:')
                    source_content = excipient_name
                else:
                    source_content = doc.metadata['source']
                context_str_line = f"[id: {source_id+1}, source: {doc.metadata['source']}, type: {doc.metadata['content_type']},"
                self.doc_previous_id_source[str(source_id+1)] = source_content #id与source多对一
                self.doc_previous_id_type[str(source_id+1)] = doc.metadata['content_type']#id与content_type多对一
                for _, head in self.headers_to_split_on:
                    if head in doc.metadata:
                        context_str_line += f" {head}: {doc.metadata[head]},"
                context_str_line = context_str_line.rstrip(",")
                self.context_str += f"{context_str_line}]\n{doc.page_content}\n\n"
        else:
            self.context_str = ""
            for source_id, doc in enumerate(contexts):
                if doc.metadata['content_type'] == "formulation":
                    drug_name = doc.page_content.split(",")[0].lstrip('Drug_Name:')
                    source_content = f"{os.path.splitext(doc.metadata['source'])[0]}, {drug_name}"
                elif doc.metadata['content_type'] == "excipient":
                    excipient_name = doc.page_content.split(",")[0].lstrip('Excipient_Name:')
                    source_content = excipient_name
                else:
                    source_content = doc.metadata['source']
                context_str_line = f"[id: {source_id+1}, source: {doc.metadata['source']}, type: {doc.metadata['content_type']},"
                self.doc_previous_id_source[str(source_id+1)] = source_content
                self.doc_previous_id_type[str(source_id+1)] = doc.metadata['content_type']
                for _, head in self.headers_to_split_on:
                    if head in doc.metadata:
                        context_str_line += f" {head}: {doc.metadata[head]},"
                context_str_line = context_str_line.rstrip(",")
                self.context_str += f"{context_str_line}]\n{doc.page_content}\n\n"
        self.context_str = self.context_str.rstrip("\n\n")

        return f"""
    You are a pharmaceutical scientist. Follow these steps:

    1. Task:
    - Think and answer: {question}.
    
    2. Context Analysis:
    - {self.context_str}.
    - If the contexts do not contain relevant information, answer based on your knowledge without referencing the contexts.
    
    3. Reference Format:
    - Do not list any citation, reference or note at the end of the answer.
    - If the context is used in the answer, cite the source in the answer with number like this [n], where n is number after id in context. Following are examples:
    Example 1: "The drug is formulated as a tablet [2]."
    Example 2: "According to the guideline [3], the dosage is 500 mg."
    - If multiple sources are used, cite them like this [n1-n2] or [n1, n2]. Following are examples:
    Example 1: "The drug is formulated as a tablet [2-4]."
    Example 2: "The drug is formulated as a tablet [2,5].
    - Following are wrong examples, do not use them:
    Wrong Example 1: "The drug is formulated as a tablet [2][3][4]."
    Wrong Example 1: "The drug is formulated as a tablet [id:2]."
    Wrong Example 2: "The drug is formulated as a tablet [ID:2]."
    - Do not output any html tags like <br>, </br>, <tr>, </tr>.
    """
         
    def ask(self, input_messages:list, pop_first:bool):
        '''
        OpenAI流式输出，返回生成器
        '''
        # This object is intentionally reused to avoid loading the retrieval
        # models per request.  Reset all request-specific state before use.
        self.structured_API_ctx = None
        self.doc_previous_id_source = {}
        self.doc_previous_id_type = {}
        self.context_str = ""
        self.citations = []

        if pop_first:
            input_messages.pop(1)
            input_messages.pop(1)
        # 使用检索器获取与问题相关的上下文
        # 获取历史问题
        user_questions = []
        for role_message in input_messages[:-1]:
            if role_message["role"] == "user":
                _, history_query_preped = self.prepare_query(role_message["content"])
                user_questions.append(history_query_preped)
        question = input_messages[-1]["content"]
        if self.rewrite_query:
            question = self.rewrite_query_LLM(question)
        # question_curated用于生成prompt，question_preped用于检索
        question_curated, question_preped = self.prepare_query(question)               
        # 拼接所有问题
        if user_questions:
            question_all = '\n'.join(user_questions) + '\n' + question_preped
        else:
            question_all = question_preped
        # 根据所有问题检索上下文
        contexts = self.retriever.retrieve(question_all)
        # 根据当前问题和上下文生成提示
        prompt = self.generate_prompt(question_curated, contexts)

        input_messages[-1] = {"role": "user", "content": prompt}

        response = self.model.chat.completions.create(
            model=self.api_model_name,
            messages=input_messages,
            max_tokens=8192,
            temperature=0.7,
            stream=True, 
            extra_body={
                        "top_k": 20,
                        "chat_template_kwargs": {"enable_thinking": True},
                        },
        )
        answer_started = False
        answers = ""
        answers_contents = ""        
        
        def _first_text(dct, keys):
            for key in keys:
                value = dct.get(key)
                if isinstance(value, str) and value:
                    return value
            return ""

        def _as_dict(obj):
            if obj is None:
                return {}
            if isinstance(obj, dict):
                return obj
            if hasattr(obj, "model_dump"):
                return obj.model_dump(exclude_none=True)
            if hasattr(obj, "dict"):
                return obj.dict(exclude_none=True)
            return {}

        reasoning_keys = (
            "reasoning_content",
            "reasoning",
            "reasoning_text",
            "thinking",
            "thinking_content",
            "think_content",
        )
        for chunk in _closing_iterator(response):
            if chunk.choices:
                choice = chunk.choices[0]
                delta = choice.delta
                delta_dict = _as_dict(delta)
                finish_reason = choice.finish_reason
                if finish_reason == 'stop':
                    ref_content = '\n\n**References**:\n' + '\n'.join(self._generate_citation())
                    answers += ref_content
                    format_answers,final_ref_content = self._check_answer_citation(answers) 
                    if self.contains_chinese(question_curated):
                        disclaimer = "\n\n> *此内容由人工智能生成，请谨慎识别其真实性。*"
                    else:
                        disclaimer = "\n\n> *This content was generated by AI. Please exercise caution in identifying its authenticity.*"
                    final_ref_content += disclaimer                   
                    final_chunk_format = {
                        "id": f"chatcmpl-{chunk.id}",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": chunk.model,
                        "choices": [{
                            "delta": {
                                "content": f"\n\n{final_ref_content}",
                                "reasoning_content": ""
                            },
                            "index": 0,
                            "finish_reason": None
                        }]
                    }
                    yield json.dumps(final_chunk_format, ensure_ascii=False)
                    continue

                # content = getattr(delta_dict, 'content', None)
                content = delta_dict.get("content") or ""
                reasoning_content = _first_text(delta_dict, reasoning_keys)
                # reasoning_content = getattr(delta, 'reasoning_content', None)
                delta_payload = None
                if reasoning_content:
                    delta_payload = {"content": "", "reasoning_content": reasoning_content}
                    answers += reasoning_content
                elif content:
                    delta_payload = {"content": content, "reasoning_content": ""}
                    answers_contents += content
                    answers += content
                
                if delta_payload:
                    openai_format = {
                        "id": f"chatcmpl-{chunk.id}",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": chunk.model,
                        "choices": [{
                            "delta": delta_payload,
                            "index": 0,
                            "finish_reason": finish_reason
                        }]
                    }
                    yield json.dumps(openai_format, ensure_ascii=False)

